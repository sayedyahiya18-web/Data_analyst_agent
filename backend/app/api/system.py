"""Reports, analysis history, jobs, agents, settings, audit, backup and the overview dashboard."""
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .. import jobs
from ..agents.agents import ALL_AGENTS
from ..agents.orchestrator import plan as plan_workflow
from ..config import get_settings
from ..db import engine
from ..models import (Analysis, AuditLog, ChatSession, Dataset, Job, MLModel, MonitoringRecord, Report, User,
                      UserSetting)
from ..security import audit, encrypt, mask, decrypt
from ..services import reporting
from ..services.llm import LLM, config_for_user
from ..storage import get_dataset, load_dataset
from .deps import DB, Admin, Analyst, CurrentUser, Session

settings = get_settings()
router = APIRouter(prefix="/api", tags=["system"])


# ---------------------------------------------------------------- jobs

def _job(j: Job) -> dict:
    return {"id": j.id, "kind": j.kind, "status": j.status, "progress": j.progress, "message": j.message,
            "result": j.result, "error": (j.error or "").splitlines()[-1] if j.error else None,
            "params": j.params, "created_at": j.created_at, "finished_at": j.finished_at}


@router.get("/jobs/{job_id}")
def get_job(job_id: str, db: Session = DB, user: User = CurrentUser):
    j = db.get(Job, job_id)
    if not j or (j.owner_id != user.id and user.role != "admin"):
        raise HTTPException(404, "Job not found")
    return _job(j)


@router.get("/jobs")
def list_jobs(limit: int = 30, db: Session = DB, user: User = CurrentUser):
    return [_job(j) for j in db.query(Job).filter_by(owner_id=user.id).order_by(Job.created_at.desc()).limit(limit)]


# ---------------------------------------------------------------- history

@router.get("/history")
def history(kind: str | None = None, dataset_id: int | None = None, limit: int = 100, offset: int = 0,
            db: Session = DB, user: User = CurrentUser):
    q = db.query(Analysis).filter_by(owner_id=user.id)
    if kind:
        q = q.filter_by(kind=kind)
    if dataset_id:
        q = q.filter_by(dataset_id=dataset_id)
    total = q.count()
    items = q.order_by(Analysis.id.desc()).offset(offset).limit(limit).all()
    names = {d.id: d.name for d in db.query(Dataset).all()}
    return {"total": total, "items": [{"id": a.id, "kind": a.kind, "title": a.title, "dataset_id": a.dataset_id,
                                       "dataset_name": names.get(a.dataset_id), "dataset_version": a.dataset_version,
                                       "created_at": a.created_at} for a in items]}


@router.get("/history/{aid}")
def history_item(aid: int, db: Session = DB, user: User = CurrentUser):
    a = db.get(Analysis, aid)
    if not a or a.owner_id != user.id:
        raise HTTPException(404, "Analysis not found")
    return {"id": a.id, "kind": a.kind, "title": a.title, "dataset_id": a.dataset_id,
            "dataset_version": a.dataset_version, "params": a.params, "result": a.result, "created_at": a.created_at}


@router.delete("/history/{aid}")
def delete_history(aid: int, db: Session = DB, user: User = CurrentUser):
    a = db.get(Analysis, aid)
    if not a or a.owner_id != user.id:
        raise HTTPException(404, "Analysis not found")
    db.delete(a)
    db.commit()
    return {"deleted": aid}


# ---------------------------------------------------------------- reports

class ReportIn(BaseModel):
    dataset_id: int
    version: int | None = None
    title: str | None = None
    sections: list[str] | None = None


@router.post("/reports")
def create_report(body: ReportIn, db: Session = DB, user: User = CurrentUser):
    ds, dv, df = load_dataset(db, user, body.dataset_id, body.version)
    analyses = [{"kind": a.kind, "created_at": a.created_at.isoformat(), "result": a.result}
                for a in db.query(Analysis).filter_by(dataset_id=ds.id, owner_id=user.id).all()]
    mods = db.query(MLModel).filter_by(dataset_id=ds.id, owner_id=user.id).order_by(MLModel.id).all()
    models = [{"algorithm": m.algorithm, "task": m.task, "target": m.target, "leaderboard": m.leaderboard,
               "details": m.details} for m in mods]
    content = reporting.build(df, {"id": ds.id, "name": ds.name, "version": dv.version}, analyses, models,
                              body.title, body.sections)
    r = Report(owner_id=user.id, dataset_id=ds.id, title=content["title"], content=content, files={})
    db.add(r)
    db.commit()
    db.refresh(r)
    audit(db, user, "report.create", str(r.id))
    return {"id": r.id, "title": r.title, "content": content, "created_at": r.created_at}


@router.get("/reports")
def list_reports(db: Session = DB, user: User = CurrentUser):
    return [{"id": r.id, "title": r.title, "dataset_id": r.dataset_id, "created_at": r.created_at,
             "sections": len(r.content.get("sections", []))}
            for r in db.query(Report).filter_by(owner_id=user.id).order_by(Report.id.desc()).all()]


def _report(db, user, rid) -> Report:
    r = db.get(Report, rid)
    if not r or r.owner_id != user.id:
        raise HTTPException(404, "Report not found")
    return r


@router.get("/reports/{rid}")
def get_report(rid: int, db: Session = DB, user: User = CurrentUser):
    r = _report(db, user, rid)
    return {"id": r.id, "title": r.title, "content": r.content, "dataset_id": r.dataset_id, "created_at": r.created_at}


@router.get("/reports/{rid}/export")
def export_report(rid: int, format: str = "pdf", db: Session = DB, user: User = CurrentUser):
    r = _report(db, user, rid)
    fmt = format.lower()
    if fmt not in ("pdf", "xlsx", "csv", "pptx"):
        raise HTTPException(400, "format must be pdf, xlsx, csv or pptx")
    if fmt == "pdf":
        path = reporting.export_pdf(r.content)
    elif fmt == "xlsx":
        df = None
        if r.dataset_id:
            try:
                _, _, df = load_dataset(db, user, r.dataset_id)
            except HTTPException:
                df = None
        path = reporting.export_xlsx(r.content, df)
    elif fmt == "csv":
        path = reporting.export_csv(r.content)
    else:
        path = reporting.export_pptx(r.content)
    r.files = {**(r.files or {}), fmt: path}
    db.commit()
    audit(db, user, "report.export", str(rid), format=fmt)
    safe = "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in r.title)[:80].strip().replace(" ", "_")
    media = {"pdf": "application/pdf", "csv": "text/csv",
             "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
             "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation"}[fmt]
    return FileResponse(path, media_type=media, filename=f"{safe}.{fmt}")


@router.delete("/reports/{rid}")
def delete_report(rid: int, db: Session = DB, user: User = CurrentUser):
    r = _report(db, user, rid)
    for p in (r.files or {}).values():
        Path(p).unlink(missing_ok=True)
    db.delete(r)
    db.commit()
    return {"deleted": rid}


# ---------------------------------------------------------------- agents

@router.get("/agents")
def agents():
    return [{"name": a.name, "role": a.role} for a in ALL_AGENTS]


class AgentIn(BaseModel):
    dataset_id: int
    version: int | None = None
    objective: str = ""
    target: str | None = None
    tune: bool = True
    horizon: int = 6


@router.post("/agents/plan")
def agent_plan(body: AgentIn, db: Session = DB, user: User = CurrentUser):
    _, _, df = load_dataset(db, user, body.dataset_id, body.version)
    p = plan_workflow(body.objective, df)
    if body.target:
        p["target"] = body.target
    return p


@router.post("/agents/run")
def agent_run(body: AgentIn, db: Session = DB, user: User = Analyst):
    _, _, df = load_dataset(db, user, body.dataset_id, body.version)
    if body.target and body.target not in df:
        raise HTTPException(400, f"Target '{body.target}' not found")
    j = jobs.submit("agent_run", user.id, body.model_dump())
    audit(db, user, "agents.run", str(body.dataset_id), objective=body.objective)
    return {"job_id": j.id, "status": j.status}


# ---------------------------------------------------------------- settings

def _settings_row(db, user) -> UserSetting:
    s = db.query(UserSetting).filter_by(owner_id=user.id).first()
    if not s:
        s = UserSetting(owner_id=user.id)
        db.add(s)
        db.commit()
        db.refresh(s)
    return s


@router.get("/settings")
def get_settings_(db: Session = DB, user: User = CurrentUser):
    s = _settings_row(db, user)
    llm = LLM(config_for_user(db, user.id))
    return {"llm_provider": s.llm_provider, "openai_key": mask(decrypt(s.openai_key_enc)) if s.openai_key_enc else None,
            "openai_model": s.openai_model or settings.openai_model,
            "openai_base_url": s.openai_base_url or settings.openai_base_url,
            "ollama_base_url": s.ollama_base_url or settings.ollama_base_url,
            "ollama_model": s.ollama_model or settings.ollama_model, "active_engine": llm.label,
            "env_openai_key": bool(settings.openai_api_key),
            "background": "celery" if jobs.celery_app is not None else "in-process thread pool",
            "database": settings.database_url.split(":")[0], "mlflow": bool(settings.mlflow_tracking_uri),
            "sandbox": {"timeout_s": settings.sandbox_timeout_s, "memory_mb": settings.sandbox_memory_mb}}


class SettingsIn(BaseModel):
    llm_provider: str | None = None
    openai_key: str | None = None
    clear_openai_key: bool = False
    openai_model: str | None = None
    openai_base_url: str | None = None
    ollama_base_url: str | None = None
    ollama_model: str | None = None


@router.put("/settings")
def put_settings(body: SettingsIn, db: Session = DB, user: User = CurrentUser):
    s = _settings_row(db, user)
    if body.llm_provider:
        if body.llm_provider not in ("auto", "openai", "ollama", "none"):
            raise HTTPException(400, "Invalid provider")
        s.llm_provider = body.llm_provider
    if body.clear_openai_key:
        s.openai_key_enc = None
    elif body.openai_key:
        s.openai_key_enc = encrypt(body.openai_key.strip())
    for f in ("openai_model", "openai_base_url", "ollama_base_url", "ollama_model"):
        v = getattr(body, f)
        if v is not None:
            setattr(s, f, v.strip() or None)
    db.commit()
    audit(db, user, "settings.update", "", provider=s.llm_provider, key_changed=bool(body.openai_key or
                                                                                      body.clear_openai_key))
    return get_settings_(db, user)


@router.post("/settings/test-llm")
def test_llm(db: Session = DB, user: User = CurrentUser):
    llm = LLM(config_for_user(db, user.id))
    if not llm.available:
        return {"ok": False, "engine": llm.label, "error": "No LLM reachable with the current settings"}
    try:
        reply = llm.chat([{"role": "user", "content": "Reply with the single word: ready"}], timeout=30)
        return {"ok": True, "engine": llm.label, "reply": reply.strip()[:100]}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "engine": llm.label, "error": str(e)[:300]}


@router.get("/audit")
def audit_log(limit: int = 200, db: Session = DB, _: User = Admin):
    users = {u.id: u.email for u in db.query(User).all()}
    return [{"id": a.id, "user": users.get(a.user_id), "action": a.action, "target": a.target, "detail": a.detail,
             "created_at": a.created_at} for a in db.query(AuditLog).order_by(AuditLog.id.desc()).limit(limit)]


@router.post("/backup")
def backup(db: Session = DB, admin: User = Admin):
    """Snapshot the metadata database plus dataset/model/report files into a zip archive."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = Path(settings.data_dir) / "backups"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"backup-{ts}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        if settings.database_url.startswith("sqlite"):
            db_file = Path(settings.database_url.replace("sqlite:///", ""))
            tmp = out_dir / f"db-{ts}.sqlite"
            raw = engine.raw_connection()
            try:
                import sqlite3
                dst = sqlite3.connect(tmp)
                raw.driver_connection.backup(dst)
                dst.close()
            finally:
                raw.close()
            z.write(tmp, "platform.db")
            tmp.unlink(missing_ok=True)
        for sub in ("datasets", "models", "reports"):
            for f in (Path(settings.data_dir) / sub).glob("*"):
                z.write(f, f"{sub}/{f.name}")
    audit(db, admin, "system.backup", path.name)
    return {"file": path.name, "size_bytes": path.stat().st_size,
            "note": None if settings.database_url.startswith("sqlite") else
            "Metadata lives in PostgreSQL; back it up with pg_dump. Files are included in this archive."}


@router.get("/backups")
def list_backups(_: User = Admin):
    d = Path(settings.data_dir) / "backups"
    return [{"file": f.name, "size_bytes": f.stat().st_size} for f in sorted(d.glob("*.zip"), reverse=True)] \
        if d.exists() else []


@router.get("/backups/{name}")
def download_backup(name: str, _: User = Admin):
    p = Path(settings.data_dir) / "backups" / Path(name).name
    if not p.exists():
        raise HTTPException(404, "Backup not found")
    return FileResponse(p, filename=p.name)


# ---------------------------------------------------------------- dashboard

@router.get("/dashboard")
def dashboard(db: Session = DB, user: User = CurrentUser):
    own = (lambda q, M: q.filter(M.owner_id == user.id)) if user.role != "admin" else (lambda q, M: q)
    datasets = own(db.query(Dataset), Dataset).order_by(Dataset.updated_at.desc()).all()
    models = own(db.query(MLModel), MLModel).order_by(MLModel.id.desc()).all()
    analyses = db.query(Analysis).filter_by(owner_id=user.id).order_by(Analysis.id.desc()).limit(8).all()
    alerts = own(db.query(MonitoringRecord), MonitoringRecord).filter(MonitoringRecord.status != "ok") \
        .order_by(MonitoringRecord.id.desc()).limit(5).all()
    running = db.query(Job).filter_by(owner_id=user.id).filter(Job.status.in_(["queued", "running"])).count()
    kinds = {}
    for a in db.query(Analysis.kind).filter_by(owner_id=user.id).all():
        kinds[a[0]] = kinds.get(a[0], 0) + 1
    total_rows = 0
    for d in datasets:
        cur = next((v for v in d.versions if v.version == d.current_version), None)
        total_rows += cur.n_rows if cur else 0
    pending = sum(1 for d in datasets for v in d.versions if not v.approved)
    return {
        "counts": {"datasets": len(datasets), "models": len(models), "analyses": sum(kinds.values()),
                   "reports": db.query(Report).filter_by(owner_id=user.id).count(),
                   "conversations": db.query(ChatSession).filter_by(owner_id=user.id).count(),
                   "rows": total_rows, "running_jobs": running, "pending_versions": pending},
        "analyses_by_kind": kinds,
        "recent_datasets": [{"id": d.id, "name": d.name, "updated_at": d.updated_at, "version": d.current_version}
                            for d in datasets[:5]],
        "recent_models": [{"id": m.id, "name": m.name, "algorithm": m.algorithm, "task": m.task, "metrics": m.metrics,
                           "created_at": m.created_at} for m in models[:5]],
        "recent_analyses": [{"id": a.id, "kind": a.kind, "title": a.title, "created_at": a.created_at}
                            for a in analyses],
        "alerts": [{"id": r.id, "status": r.status, "summary": r.summary, "kind": r.kind, "created_at": r.created_at}
                   for r in alerts],
    }
