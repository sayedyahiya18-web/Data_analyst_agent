"""Central orchestrator: plans an agent workflow from the user's objective, manages dependencies,
shares context between agents, validates outputs and persists every artefact."""
import time

from ..db import SessionLocal
from ..models import Dataset, MLModel, Report, User
from ..services import nlq, persist, reporting
from ..storage import get_version, load_frame
from ..utils import jsonable
from .agents import ALL_AGENTS, AgentResult, classify_objective

DEPENDENCIES = {
    "Data Understanding": [],
    "Data Cleaning": ["Data Understanding"],
    "Data Analyst": ["Data Cleaning"],
    "Statistical": ["Data Analyst"],
    "Machine Learning": ["Data Cleaning"],
    "Predictive": ["Data Cleaning"],
    "Explainability": ["Machine Learning"],
    "Insights": ["Data Cleaning"],
    "Validation": ["Data Analyst"],
    "Reporting": ["Validation"],
}

WORKFLOWS = {
    "full": ["Data Understanding", "Data Cleaning", "Data Analyst", "Statistical", "Machine Learning", "Predictive",
             "Explainability", "Insights", "Validation", "Reporting"],
    "prediction": ["Data Understanding", "Data Cleaning", "Data Analyst", "Statistical", "Machine Learning",
                   "Explainability", "Insights", "Validation", "Reporting"],
    "forecast": ["Data Understanding", "Data Cleaning", "Data Analyst", "Predictive", "Insights", "Validation",
                 "Reporting"],
    "segmentation": ["Data Understanding", "Data Cleaning", "Data Analyst", "Machine Learning", "Explainability",
                     "Validation", "Reporting"],
    "root_cause": ["Data Understanding", "Data Cleaning", "Data Analyst", "Insights", "Statistical", "Validation",
                   "Reporting"],
}


def plan(objective: str, df) -> dict:
    kind = classify_objective(objective)
    cols = list(df.columns)
    matched = nlq.match_columns(objective or "", cols)
    from ..services.ingestion import semantic_type
    target = metric = None
    for c in matched:
        sem = semantic_type(df[c])
        if kind == "prediction" and target is None and sem not in ("identifier", "text", "datetime"):
            target = c
        if sem == "numeric" and metric is None:
            metric = c
    steps = [{"agent": a, "depends_on": [d for d in DEPENDENCIES[a] if d in WORKFLOWS[kind]]} for a in WORKFLOWS[kind]]
    return {"objective": objective, "objective_kind": kind, "target": target, "metric": metric, "steps": steps}


def run_workflow(params: dict, owner_id: int, progress) -> dict:
    agents = {a.name: a for a in ALL_AGENTS}
    with SessionLocal() as db:
        ds = db.get(Dataset, params["dataset_id"])
        dv = get_version(db, ds, params.get("version"))
        df = load_frame(dv.path)
        ds_info = {"id": ds.id, "name": ds.name, "version": dv.version}
    p = plan(params.get("objective", ""), df)
    if params.get("target"):
        p["target"] = params["target"]
    ctx = {"df": df, "objective_kind": p["objective_kind"], "target": p["target"], "metric": p["metric"],
           "tune": params.get("tune", True), "horizon": params.get("horizon", 6)}
    trace: list[dict] = []
    status: dict[str, str] = {}
    n = len(p["steps"])

    def report_builder(c):
        return _persist_and_report(c, owner_id, ds_info, dv.version, trace)

    ctx["report_builder"] = report_builder
    for i, step in enumerate(p["steps"]):
        name = step["agent"]
        progress(i / n, f"{name} agent")
        ctx["progress_cb"] = lambda f, m="", i=i: progress((i + f) / n, f"{name}: {m}")
        blocked = [d for d in step["depends_on"] if status.get(d) == "failed"]
        t0 = time.time()
        if blocked:
            res = AgentResult(name, "skipped", f"Skipped because {', '.join(blocked)} failed.")
        else:
            try:
                res = agents[name].run(ctx)
            except Exception as e:  # noqa: BLE001
                res = AgentResult(name, "failed", f"{type(e).__name__}: {e}")
        status[name] = res.status
        entry = res.dict()
        entry.update(role=agents[name].role, seconds=round(time.time() - t0, 2), depends_on=step["depends_on"])
        # Keep the trace compact: drop heavy payloads that are persisted separately.
        entry["output"] = {k: v for k, v in entry["output"].items() if k not in ("charts", "baseline")} \
            if name not in ("Validation", "Reporting") else entry["output"]
        trace.append(entry)
    progress(1.0, "Workflow complete")
    final = {"plan": p, "trace": trace, "dataset": ds_info,
             "validation": ctx.get("validation", []),
             "report_id": next((t["output"].get("id") for t in trace if t["agent"] == "Reporting"
                                and t["status"] == "succeeded"), None),
             "model_id": ctx.get("model_id"), "pending_version": ctx.get("pending_version")}
    with SessionLocal() as db:
        a = persist.save_analysis(db, owner_id, ds_info["id"], ds_info["version"], "agent_run",
                                  f"Autonomous analysis: {params.get('objective') or 'full analysis'}", params, final)
        final["analysis_id"] = a.id
    return jsonable(final)


def _persist_and_report(ctx: dict, owner_id: int, ds_info: dict, version: int, trace: list[dict]) -> dict:
    """Persist intermediate artefacts, then assemble the report from them."""
    with SessionLocal() as db:
        ds = db.get(Dataset, ds_info["id"])
        did = ds.id
        if ctx.get("cleaning_plan"):
            user = db.get(User, owner_id)
            if user and (user.role == "admin" or ds.owner_id == owner_id):
                dv = persist.add_version(db, ds, ctx["df"], "Cleaned by Data Cleaning agent (pending approval)",
                                         ctx["cleaning_log"], approved=False)
                ctx["pending_version"] = dv.version
        if ctx.get("eda"):
            persist.save_analysis(db, owner_id, did, version, "eda", "EDA (agent)", {}, ctx["eda"])
        for t in ctx.get("tests", []):
            if "result" in t:
                persist.save_analysis(db, owner_id, did, version, "stats", f"{t['result']['test']} (agent)",
                                      {"test": t["test"], **t["params"]}, t["result"])
        if ctx.get("model_result"):
            m = persist.save_model(db, owner_id, did, version, ctx["model_result"])
            ctx["model_id"] = m.id
        if ctx.get("forecast"):
            persist.save_analysis(db, owner_id, did, version, "forecast", f"Forecast of {ctx.get('metric')} (agent)",
                                  {}, ctx["forecast"])
        if ctx.get("explanation"):
            persist.save_analysis(db, owner_id, did, version, "explain", "Global SHAP (agent)",
                                  {"model_id": ctx.get("model_id")}, ctx["explanation"])
        if ctx.get("insights"):
            persist.save_analysis(db, owner_id, did, version, "insights", f"Insights on {ctx['insights']['metric']} (agent)",
                                  {}, ctx["insights"])
        from ..models import Analysis
        analyses = [{"kind": a.kind, "created_at": a.created_at.isoformat(), "result": a.result}
                    for a in db.query(Analysis).filter_by(dataset_id=did, owner_id=owner_id).all()]
        models = [{"algorithm": m.algorithm, "task": m.task, "target": m.target, "leaderboard": m.leaderboard,
                   "details": m.details} for m in db.query(MLModel).filter_by(id=ctx.get("model_id")).all()] \
            if ctx.get("model_id") else []
        content = reporting.build(ctx["df"], ds_info, analyses, models)
        content["agent_trace"] = [{"agent": t["agent"], "status": t["status"], "summary": t["summary"]} for t in trace]
        content["validation"] = ctx.get("validation", [])
        rep = Report(owner_id=owner_id, dataset_id=did, title=content["title"], content=jsonable(content), files={})
        db.add(rep)
        db.commit()
        db.refresh(rep)
        return {"id": rep.id, "sections": len(content["sections"])}
