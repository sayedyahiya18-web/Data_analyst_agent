"""Data workspace: upload, samples, preview, versions/approval, merge, cleaning, connections."""
import io
import json
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy import or_

from ..config import get_settings
from ..models import Connection, Dataset, DatasetVersion, User
from ..sample_data import SAMPLES
from ..security import audit, can_read_dataset, decrypt, encrypt
from ..services import cleaning, eda, ingestion, persist
from ..storage import get_dataset, get_version, load_dataset
from ..utils import df_records, jsonable
from .deps import DB, Analyst, CurrentUser, Session

settings = get_settings()
router = APIRouter(prefix="/api", tags=["data"])


def _ds_out(ds: Dataset, user: User | None = None) -> dict:
    cur = next((v for v in ds.versions if v.version == ds.current_version), None)
    return {"id": ds.id, "name": ds.name, "description": ds.description, "source_type": ds.source_type,
            "source_detail": ds.source_detail, "current_version": ds.current_version, "owner_id": ds.owner_id,
            "shared_with": ds.shared_with, "created_at": ds.created_at, "updated_at": ds.updated_at,
            "n_rows": cur.n_rows if cur else None, "n_cols": cur.n_cols if cur else None,
            "size_bytes": cur.size_bytes if cur else None,
            "pending_versions": [v.version for v in ds.versions if not v.approved],
            "is_owner": user is not None and ds.owner_id == user.id}


def _v_out(v: DatasetVersion) -> dict:
    return {"version": v.version, "n_rows": v.n_rows, "n_cols": v.n_cols, "size_bytes": v.size_bytes,
            "note": v.note, "operations": v.operations, "approved": v.approved, "created_at": v.created_at}


# ---------------------------------------------------------------- datasets

@router.get("/datasets")
def list_datasets(db: Session = DB, user: User = CurrentUser):
    q = db.query(Dataset)
    if user.role != "admin":
        q = q.filter(or_(Dataset.owner_id == user.id))
    own = q.order_by(Dataset.updated_at.desc()).all()
    shared = [d for d in db.query(Dataset).filter(Dataset.owner_id != user.id).all()
              if user.id in (d.shared_with or [])] if user.role != "admin" else []
    return [_ds_out(d, user) for d in own + shared]


@router.post("/datasets/upload")
async def upload(file: UploadFile = File(...), name: str = Form(""), description: str = Form(""),
                 sheet: str = Form(""), db: Session = DB, user: User = Analyst):
    data = await file.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File exceeds {settings.max_upload_mb} MB")
    try:
        raw = ingestion.read_file(file.filename or "upload.csv", data, sheet or None)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"Could not parse file: {e}")
    if raw.empty:
        raise HTTPException(400, "The file contains no rows")
    df, conversions = ingestion.infer_types(raw)
    ds = persist.create_dataset(db, user.id, name or Path(file.filename or "dataset").stem, df, "upload",
                                {"filename": file.filename, "bytes": len(data), "type_conversions": conversions},
                                description, note=f"Imported from {file.filename}")
    audit(db, user, "dataset.upload", str(ds.id), filename=file.filename, rows=len(df))
    return {**_ds_out(ds, user), "type_conversions": conversions}


@router.get("/samples")
def list_samples():
    return [{"key": k, "name": v[0], "description": v[1]} for k, v in SAMPLES.items()]


@router.post("/samples/{key}")
def load_sample(key: str, db: Session = DB, user: User = Analyst):
    if key not in SAMPLES:
        raise HTTPException(404, "Unknown sample")
    name, desc, fn = SAMPLES[key]
    df, conv = ingestion.infer_types(fn())
    ds = persist.create_dataset(db, user.id, name, df, "sample", {"sample": key}, desc, "Generated sample data")
    audit(db, user, "dataset.sample", str(ds.id), sample=key)
    return _ds_out(ds, user)


@router.get("/datasets/{dataset_id}")
def dataset_detail(dataset_id: int, db: Session = DB, user: User = CurrentUser):
    ds = get_dataset(db, user, dataset_id)
    return {**_ds_out(ds, user), "versions": [_v_out(v) for v in ds.versions]}


class DatasetPatch(BaseModel):
    name: str | None = None
    description: str | None = None
    shared_with_emails: list[str] | None = None


@router.patch("/datasets/{dataset_id}")
def patch_dataset(dataset_id: int, body: DatasetPatch, db: Session = DB, user: User = Analyst):
    ds = get_dataset(db, user, dataset_id, write=True)
    if body.name is not None:
        ds.name = body.name
    if body.description is not None:
        ds.description = body.description
    if body.shared_with_emails is not None:
        users = db.query(User).filter(User.email.in_([e.lower() for e in body.shared_with_emails])).all()
        ds.shared_with = [u.id for u in users if u.id != ds.owner_id]
    db.commit()
    audit(db, user, "dataset.update", str(ds.id), shared_with=ds.shared_with)
    return _ds_out(ds, user)


@router.delete("/datasets/{dataset_id}")
def delete_dataset(dataset_id: int, confirm: bool = False, db: Session = DB, user: User = Analyst):
    if not confirm:
        raise HTTPException(400, "Deletion is permanent. Repeat the request with confirm=true to proceed.")
    ds = get_dataset(db, user, dataset_id, write=True)
    paths = [v.path for v in ds.versions]
    db.delete(ds)
    db.commit()
    for p in paths:
        Path(p).unlink(missing_ok=True)
    audit(db, user, "dataset.delete", str(dataset_id))
    return {"deleted": dataset_id}


@router.get("/datasets/{dataset_id}/preview")
def preview(dataset_id: int, version: int | None = None, offset: int = 0, limit: int = Query(100, le=1000),
            sort: str | None = None, desc: bool = False, search: str | None = None, db: Session = DB,
            user: User = CurrentUser):
    ds, dv, df = load_dataset(db, user, dataset_id, version)
    if search:
        mask = pd.Series(False, index=df.index)
        for c in df.columns:
            mask |= df[c].astype(str).str.contains(search, case=False, na=False, regex=False)
        df = df[mask]
    if sort and sort in df.columns:
        df = df.sort_values(sort, ascending=not desc)
    page = df.iloc[offset: offset + limit]
    return {**df_records(page), "total_rows": len(df), "offset": offset, "version": dv.version,
            "dtypes": {c: str(t) for c, t in df.dtypes.items()}}


@router.get("/datasets/{dataset_id}/schema")
def get_schema(dataset_id: int, version: int | None = None, db: Session = DB, user: User = CurrentUser):
    ds, dv, df = load_dataset(db, user, dataset_id, version)
    return {"version": dv.version, "n_rows": len(df), "n_cols": df.shape[1], "columns": ingestion.schema(df),
            "memory_mb": round(df.memory_usage(deep=True).sum() / 1e6, 2)}


@router.get("/datasets/{dataset_id}/column/{column}")
def column_profile(dataset_id: int, column: str, version: int | None = None, db: Session = DB,
                   user: User = CurrentUser):
    ds, dv, df = load_dataset(db, user, dataset_id, version)
    if column not in df:
        raise HTTPException(404, "Column not found")
    s = df[column]
    sem = ingestion.semantic_type(s)
    out = {"name": column, "semantic_type": sem, "dtype": str(s.dtype)}
    if sem == "numeric":
        out["stats"] = eda.describe_numeric(df, [column])[0]
        out["figure"] = eda.charts.distribution(s)
    elif sem == "datetime":
        out["stats"] = {"min": s.min(), "max": s.max(), "missing": int(s.isna().sum())}
        vc = s.dt.to_period("M").astype(str).value_counts().sort_index()
        out["figure"] = eda.charts.bar(vc.index.tolist(), vc.values.tolist(), "", "Month", "Rows")
    else:
        out["stats"] = eda.describe_categorical(df, [column], top=20)[0]
        vc = s.astype(str).value_counts().head(25)
        out["figure"] = eda.charts.bar(vc.index.tolist(), vc.values.tolist(), "", column, "Count")
    return jsonable(out)


class ChartIn(BaseModel):
    chart: str
    x: str | None = None
    y: str | None = None
    color: str | None = None
    agg: str = "sum"
    version: int | None = None


@router.post("/datasets/{dataset_id}/chart")
def custom_chart(dataset_id: int, body: ChartIn, db: Session = DB, user: User = CurrentUser):
    ds, dv, df = load_dataset(db, user, dataset_id, body.version)
    for c in (body.x, body.y, body.color):
        if c and c not in df:
            raise HTTPException(400, f"Column '{c}' not found")
    if body.agg not in ("sum", "mean", "median", "count", "min", "max"):
        raise HTTPException(400, "Invalid aggregation")
    return eda.column_chart(df, body.chart, body.x, body.y, body.color, body.agg)


@router.get("/datasets/{dataset_id}/download")
def download(dataset_id: int, version: int | None = None, fmt: str = "csv", db: Session = DB,
             user: User = CurrentUser):
    ds, dv, df = load_dataset(db, user, dataset_id, version)
    buf = io.BytesIO()
    if fmt == "xlsx":
        df.to_excel(buf, index=False)
        media = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    elif fmt == "parquet":
        df.to_parquet(buf, index=False)
        media = "application/octet-stream"
    else:
        fmt = "csv"
        buf.write(df.to_csv(index=False).encode())
        media = "text/csv"
    buf.seek(0)
    audit(db, user, "dataset.download", str(dataset_id), version=dv.version, fmt=fmt)
    fname = f"{ds.name}_v{dv.version}.{fmt}".replace(" ", "_")
    return StreamingResponse(buf, media_type=media, headers={"Content-Disposition": f'attachment; filename="{fname}"'})


# ---------------------------------------------------------------- versions & approval

@router.post("/datasets/{dataset_id}/versions/{version}/approve")
def approve_version(dataset_id: int, version: int, db: Session = DB, user: User = Analyst):
    ds = get_dataset(db, user, dataset_id, write=True)
    dv = get_version(db, ds, version)
    dv.approved = True
    ds.current_version = dv.version
    db.commit()
    audit(db, user, "dataset.version_approve", str(dataset_id), version=version)
    return _ds_out(ds, user)


@router.delete("/datasets/{dataset_id}/versions/{version}")
def reject_version(dataset_id: int, version: int, db: Session = DB, user: User = Analyst):
    ds = get_dataset(db, user, dataset_id, write=True)
    dv = get_version(db, ds, version)
    if dv.version == 1:
        raise HTTPException(400, "The original version cannot be deleted")
    if dv.version == ds.current_version:
        raise HTTPException(400, "Switch to another version before deleting the current one")
    Path(dv.path).unlink(missing_ok=True)
    db.delete(dv)
    db.commit()
    audit(db, user, "dataset.version_delete", str(dataset_id), version=version)
    return {"deleted": version}


@router.post("/datasets/{dataset_id}/current/{version}")
def set_current(dataset_id: int, version: int, db: Session = DB, user: User = Analyst):
    ds = get_dataset(db, user, dataset_id, write=True)
    dv = get_version(db, ds, version)
    if not dv.approved:
        raise HTTPException(400, "Approve this version before making it current")
    ds.current_version = version
    db.commit()
    audit(db, user, "dataset.set_current", str(dataset_id), version=version)
    return _ds_out(ds, user)


# ---------------------------------------------------------------- merge

class MergeIn(BaseModel):
    left_id: int
    right_id: int
    how: str = "inner"
    left_on: list[str] | None = None
    right_on: list[str] | None = None
    name: str | None = None


@router.post("/datasets/merge")
def merge(body: MergeIn, db: Session = DB, user: User = Analyst):
    l_ds, l_v, left = load_dataset(db, user, body.left_id)
    r_ds, r_v, right = load_dataset(db, user, body.right_id)
    try:
        out = ingestion.merge_frames(left, right, body.how, body.left_on, body.right_on)
    except (ValueError, KeyError) as e:
        raise HTTPException(400, str(e))
    if len(out) > 20_000_000:
        raise HTTPException(400, "Merged result is too large; check the join keys")
    ds = persist.create_dataset(db, user.id, body.name or f"{l_ds.name} ⋈ {r_ds.name}", out, "merge",
                                {"left": [l_ds.id, l_v.version], "right": [r_ds.id, r_v.version], "how": body.how,
                                 "left_on": body.left_on, "right_on": body.right_on},
                                note=f"{body.how} merge")
    audit(db, user, "dataset.merge", str(ds.id))
    return {**_ds_out(ds, user), "rows_left": len(left), "rows_right": len(right), "rows_out": len(out)}


# ---------------------------------------------------------------- cleaning

@router.get("/cleaning/{dataset_id}/assess")
def assess(dataset_id: int, version: int | None = None, db: Session = DB, user: User = CurrentUser):
    ds, dv, df = load_dataset(db, user, dataset_id, version)
    return {"version": dv.version, **cleaning.assess(df)}


class PlanIn(BaseModel):
    plan: list[dict]
    version: int | None = None
    approve: bool = False
    note: str = ""


@router.get("/cleaning/operations")
def cleaning_ops():
    return sorted(cleaning.OPS.keys())


@router.post("/cleaning/{dataset_id}/preview")
def preview_plan(dataset_id: int, body: PlanIn, db: Session = DB, user: User = CurrentUser):
    ds, dv, df = load_dataset(db, user, dataset_id, body.version)
    try:
        out, log = cleaning.apply_plan(df, body.plan)
    except (ValueError, KeyError, TypeError) as e:
        raise HTTPException(400, str(e))
    before, after = cleaning.assess(df), cleaning.assess(out)
    return {"log": log, "comparison": cleaning.compare(before, after), "after_issues": after["issues"],
            "preview": df_records(out, 50)}


@router.post("/cleaning/{dataset_id}/apply")
def apply_plan(dataset_id: int, body: PlanIn, db: Session = DB, user: User = Analyst):
    """Create a new version. It becomes current only when the user explicitly approves it."""
    ds = get_dataset(db, user, dataset_id, write=True)
    dv = get_version(db, ds, body.version)
    from ..storage import load_frame
    df = load_frame(dv.path)
    try:
        out, log = cleaning.apply_plan(df, body.plan)
    except (ValueError, KeyError, TypeError) as e:
        raise HTTPException(400, str(e))
    before, after = cleaning.assess(df), cleaning.assess(out)
    comp = cleaning.compare(before, after)
    new_v = persist.add_version(db, ds, out, body.note or f"Cleaned from v{dv.version}", log, approved=body.approve)
    persist.save_analysis(db, user.id, ds.id, new_v.version, "cleaning", f"Cleaning — {ds.name} v{new_v.version}",
                          {"plan": body.plan, "from_version": dv.version}, {"log": log, "comparison": comp})
    audit(db, user, "dataset.clean", str(ds.id), new_version=new_v.version, approved=body.approve)
    return {"version": _v_out(new_v), "comparison": comp, "log": log, "dataset": _ds_out(ds, user)}


# ---------------------------------------------------------------- connections

class ConnIn(BaseModel):
    name: str
    kind: str  # postgresql | mysql | mongodb | sqlite | api
    url: str
    database: str | None = None
    headers: dict | None = None


def _conn_out(c: Connection) -> dict:
    return {"id": c.id, "name": c.name, "kind": c.kind, "meta": c.meta, "created_at": c.created_at}


def _test(kind: str, url: str, database: str | None) -> list[str]:
    if kind in ("postgresql", "mysql", "sqlite"):
        return ingestion.sql_list_tables(kind, url)
    if kind == "mongodb":
        if not database:
            raise ValueError("MongoDB connections require a database name")
        return ingestion.mongo_list_collections(url, database)
    if kind == "api":
        df = ingestion.api_read(url)
        return [f"{len(df)} records, {df.shape[1]} fields"]
    raise ValueError("Unsupported connection type")


@router.get("/connections")
def list_connections(db: Session = DB, user: User = CurrentUser):
    return [_conn_out(c) for c in db.query(Connection).filter_by(owner_id=user.id).all()]


@router.post("/connections/test")
def test_connection(body: ConnIn, user: User = Analyst):
    try:
        items = _test(body.kind, body.url, body.database)
        return {"ok": True, "items": items[:200]}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": str(e)[:500]}


@router.post("/connections")
def create_connection(body: ConnIn, db: Session = DB, user: User = Analyst):
    if body.kind not in ("postgresql", "mysql", "mongodb", "sqlite", "api"):
        raise HTTPException(400, "Unsupported connection type")
    secret = json.dumps({"url": body.url, "headers": body.headers or {}})
    c = Connection(owner_id=user.id, name=body.name, kind=body.kind, secret_enc=encrypt(secret),
                   meta={"database": body.database})
    db.add(c)
    db.commit()
    db.refresh(c)
    audit(db, user, "connection.create", str(c.id), kind=body.kind)
    return _conn_out(c)


def _get_conn(db, user, cid) -> tuple[Connection, dict]:
    c = db.get(Connection, cid)
    if not c or c.owner_id != user.id:
        raise HTTPException(404, "Connection not found")
    return c, json.loads(decrypt(c.secret_enc))


@router.delete("/connections/{cid}")
def delete_connection(cid: int, db: Session = DB, user: User = Analyst):
    c, _ = _get_conn(db, user, cid)
    db.delete(c)
    db.commit()
    audit(db, user, "connection.delete", str(cid))
    return {"deleted": cid}


@router.get("/connections/{cid}/objects")
def connection_objects(cid: int, db: Session = DB, user: User = CurrentUser):
    c, sec = _get_conn(db, user, cid)
    try:
        return {"items": _test(c.kind, sec["url"], c.meta.get("database"))}
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"Connection failed: {e}")


class ImportIn(BaseModel):
    name: str
    table: str | None = None
    query: str | None = None
    collection: str | None = None
    filter_json: str | None = None
    params: dict | None = None
    record_path: str | None = None
    limit: int = 1_000_000


@router.post("/connections/{cid}/import")
def import_from_connection(cid: int, body: ImportIn, db: Session = DB, user: User = Analyst):
    c, sec = _get_conn(db, user, cid)
    try:
        if c.kind in ("postgresql", "mysql", "sqlite"):
            raw = ingestion.sql_read(c.kind, sec["url"], body.table, body.query, body.limit)
        elif c.kind == "mongodb":
            raw = ingestion.mongo_read(sec["url"], c.meta.get("database"), body.collection or body.table,
                                       body.filter_json, body.limit)
        else:
            raw = ingestion.api_read(sec["url"], sec.get("headers"), body.params, body.record_path)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"Import failed: {e}")
    if raw.empty:
        raise HTTPException(400, "The source returned no rows")
    df, conv = ingestion.infer_types(raw)
    ds = persist.create_dataset(db, user.id, body.name, df, "api" if c.kind == "api" else "database",
                                {"connection_id": c.id, "kind": c.kind, "table": body.table, "query": body.query,
                                 "collection": body.collection, "type_conversions": conv},
                                note=f"Imported from {c.name}")
    audit(db, user, "dataset.import", str(ds.id), connection=c.id)
    return _ds_out(ds, user)


class ApiImportIn(BaseModel):
    name: str
    url: str
    headers: dict | None = None
    params: dict | None = None
    record_path: str | None = None


@router.post("/ingest/api")
def ingest_api(body: ApiImportIn, db: Session = DB, user: User = Analyst):
    try:
        raw = ingestion.api_read(body.url, body.headers, body.params, body.record_path)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"API import failed: {e}")
    df, conv = ingestion.infer_types(raw)
    ds = persist.create_dataset(db, user.id, body.name, df, "api", {"url": body.url, "type_conversions": conv},
                                note=f"Imported from {body.url}")
    audit(db, user, "dataset.import_api", str(ds.id), url=body.url)
    return _ds_out(ds, user)
