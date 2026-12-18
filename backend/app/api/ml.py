"""Machine learning studio, predictions/forecasting, explainability, what-if and monitoring."""
import io
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .. import jobs
from ..models import MLModel, MonitoringRecord, User
from ..security import audit
from ..services import automl, explain, monitoring, persist, predictive, whatif
from ..storage import get_dataset, get_version, load_dataset, load_frame
from ..utils import df_records, jsonable
from .deps import DB, Analyst, CurrentUser, Session

router = APIRouter(prefix="/api", tags=["ml"])


def _model_out(m: MLModel, full: bool = False) -> dict:
    d = {"id": m.id, "name": m.name, "task": m.task, "target": m.target, "algorithm": m.algorithm,
         "version": m.version, "metrics": m.metrics, "dataset_id": m.dataset_id, "dataset_version": m.dataset_version,
         "features": m.features, "status": m.status, "created_at": m.created_at}
    if full:
        d["leaderboard"] = m.leaderboard
        d["details"] = {k: v for k, v in (m.details or {}).items() if k not in ("baseline",)}
    return d


def _get_model(db, user, mid) -> MLModel:
    m = db.get(MLModel, mid)
    if not m or (m.owner_id != user.id and user.role != "admin"):
        raise HTTPException(404, "Model not found")
    if not Path(m.path).exists():
        raise HTTPException(410, "Model artefact missing from storage")
    return m


# ---------------------------------------------------------------- training

@router.get("/ml/{dataset_id}/suggest")
def suggest(dataset_id: int, version: int | None = None, db: Session = DB, user: User = CurrentUser):
    _, _, df = load_dataset(db, user, dataset_id, version)
    s = automl.suggest_target(df)
    if s["suggested"]:
        feats, excluded = automl.select_features(df, s["suggested"])
        s.update(features=feats, excluded=excluded)
    s["algorithms"] = {"classification": list(automl._candidates("classification", len(df)).keys()),
                       "regression": list(automl._candidates("regression", len(df)).keys())}
    return jsonable(s)


class TrainIn(BaseModel):
    dataset_id: int
    version: int | None = None
    target: str | None = None
    task: str | None = None
    features: list[str] | None = None
    algorithms: list[str] | None = None
    tune: bool = True
    test_size: float = 0.2
    cv_folds: int = 5
    n_clusters: int | None = None
    name: str | None = None


@router.post("/ml/train")
def train(body: TrainIn, db: Session = DB, user: User = Analyst):
    _, _, df = load_dataset(db, user, body.dataset_id, body.version)
    if body.task not in (None, "classification", "regression", "clustering"):
        raise HTTPException(400, "task must be classification, regression or clustering")
    if body.task != "clustering" and body.target and body.target not in df:
        raise HTTPException(400, f"Target '{body.target}' not found")
    if body.task != "clustering" and not body.target:
        body.task = "clustering"
    if not 0.05 <= body.test_size <= 0.5:
        raise HTTPException(400, "test_size must be between 0.05 and 0.5")
    j = jobs.submit("train_model", user.id, body.model_dump())
    audit(db, user, "ml.train", str(body.dataset_id), target=body.target)
    return {"job_id": j.id, "status": j.status}


@router.get("/ml/models")
def list_models(dataset_id: int | None = None, db: Session = DB, user: User = CurrentUser):
    q = db.query(MLModel)
    if user.role != "admin":
        q = q.filter_by(owner_id=user.id)
    if dataset_id:
        q = q.filter_by(dataset_id=dataset_id)
    return [_model_out(m) for m in q.order_by(MLModel.id.desc()).all()]


@router.get("/ml/models/{mid}")
def model_detail(mid: int, db: Session = DB, user: User = CurrentUser):
    return _model_out(_get_model(db, user, mid), full=True)


class ModelPatch(BaseModel):
    name: str | None = None
    status: str | None = None


@router.patch("/ml/models/{mid}")
def patch_model(mid: int, body: ModelPatch, db: Session = DB, user: User = Analyst):
    m = _get_model(db, user, mid)
    if body.name:
        m.name = body.name
    if body.status:
        if body.status not in ("active", "archived"):
            raise HTTPException(400, "status must be active or archived")
        m.status = body.status
    db.commit()
    return _model_out(m)


@router.delete("/ml/models/{mid}")
def delete_model(mid: int, confirm: bool = False, db: Session = DB, user: User = Analyst):
    if not confirm:
        raise HTTPException(400, "Deletion is permanent. Repeat with confirm=true.")
    m = _get_model(db, user, mid)
    Path(m.path).unlink(missing_ok=True)
    db.delete(m)
    db.commit()
    audit(db, user, "ml.delete", str(mid))
    return {"deleted": mid}


# ---------------------------------------------------------------- prediction

class PredictIn(BaseModel):
    model_id: int
    rows: list[dict] | None = None
    dataset_id: int | None = None
    version: int | None = None
    interval: float = 0.9
    save: bool = True


@router.post("/predict/batch")
def predict(body: PredictIn, db: Session = DB, user: User = CurrentUser):
    m = _get_model(db, user, body.model_id)
    bundle = automl.load(m.path)
    if body.rows:
        df = pd.DataFrame(body.rows)
        ref = _training_frame(db, user, m)
        for c in m.features:
            if c in df and ref is not None and c in ref:
                if pd.api.types.is_numeric_dtype(ref[c]):
                    df[c] = pd.to_numeric(df[c], errors="coerce")
                elif pd.api.types.is_datetime64_any_dtype(ref[c]):
                    df[c] = pd.to_datetime(df[c], errors="coerce")
        ds_id = m.dataset_id
        ver = None
    elif body.dataset_id:
        ds, dv, df = load_dataset(db, user, body.dataset_id, body.version)
        ds_id, ver = ds.id, dv.version
    else:
        raise HTTPException(400, "Provide rows or a dataset")
    try:
        r = predictive.predict_with_model(bundle, m.metrics, df, alpha=round(1 - body.interval, 4))
    except ValueError as e:
        raise HTTPException(400, str(e))
    full = r["rows"]
    out = {"summary": r["summary"], "interval_level": r["interval_level"], "task": m.task,
           "preview": {"columns": full["columns"], "rows": full["rows"][:200], "total_rows": full["total_rows"]}}
    if body.save and body.dataset_id:
        a = persist.save_analysis(db, user.id, ds_id, ver, "prediction", f"Predictions — model #{m.id}",
                                  {"model_id": m.id}, {"summary": r["summary"], "task": m.task,
                                                       "preview": {**out["preview"], "rows": full["rows"][:100]}})
        out["analysis_id"] = a.id
    return jsonable(out)


@router.post("/predict/batch/download")
def predict_download(body: PredictIn, db: Session = DB, user: User = CurrentUser):
    m = _get_model(db, user, body.model_id)
    if not body.dataset_id:
        raise HTTPException(400, "Provide a dataset")
    _, _, df = load_dataset(db, user, body.dataset_id, body.version)
    pred = automl.predict(automl.load(m.path), df)
    buf = io.StringIO()
    pd.concat([df.reset_index(drop=True), pred.reset_index(drop=True)], axis=1).to_csv(buf, index=False)
    return StreamingResponse(io.BytesIO(buf.getvalue().encode()), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="predictions_model{m.id}.csv"'})


class ForecastIn(BaseModel):
    dataset_id: int
    version: int | None = None
    date_col: str
    value_col: str
    horizon: int = 12
    freq: str | None = None
    agg: str = "sum"
    alpha: float = 0.05


@router.post("/predict/forecast")
def forecast(body: ForecastIn, db: Session = DB, user: User = CurrentUser):
    _, _, df = load_dataset(db, user, body.dataset_id, body.version)
    for c in (body.date_col, body.value_col):
        if c not in df:
            raise HTTPException(400, f"Column '{c}' not found")
    if body.freq not in (None, "D", "W", "MS", "QS", "YS") or body.agg not in ("sum", "mean", "count", "max", "min"):
        raise HTTPException(400, "Invalid frequency or aggregation")
    if not 1 <= body.horizon <= 365:
        raise HTTPException(400, "horizon must be between 1 and 365")
    j = jobs.submit("forecast", user.id, body.model_dump())
    return {"job_id": j.id, "status": j.status}


class AnomalyIn(BaseModel):
    dataset_id: int
    version: int | None = None
    columns: list[str] | None = None
    contamination: float = 0.02


@router.post("/predict/anomalies")
def anomalies(body: AnomalyIn, db: Session = DB, user: User = CurrentUser):
    ds, dv, df = load_dataset(db, user, body.dataset_id, body.version)
    if not 0.001 <= body.contamination <= 0.3:
        raise HTTPException(400, "contamination must be between 0.001 and 0.3")
    r = predictive.anomaly_scores(df, body.columns, body.contamination)
    a = persist.save_analysis(db, user.id, ds.id, dv.version, "anomalies", "Anomaly detection", body.model_dump(),
                              {k: v for k, v in r.items() if k != "chart"})
    top = r["top"]
    return {"analysis_id": a.id, **{k: v for k, v in r.items() if k != "top"},
            "top": df_records(pd.DataFrame(top)) if top else {"columns": [], "rows": [], "total_rows": 0}}


# ---------------------------------------------------------------- explainability

class ExplainGlobalIn(BaseModel):
    model_id: int
    n: int = 400
    class_index: int | None = None


@router.post("/explain/global")
def explain_global(body: ExplainGlobalIn, db: Session = DB, user: User = CurrentUser):
    m = _get_model(db, user, body.model_id)
    if m.task == "clustering":
        raise HTTPException(400, "Clustering models are explained by their cluster profiles")
    j = jobs.submit("explain_global", user.id, body.model_dump())
    return {"job_id": j.id, "status": j.status}


@router.get("/explain/latest/{mid}")
def explain_latest(mid: int, db: Session = DB, user: User = CurrentUser):
    from ..models import Analysis
    m = _get_model(db, user, mid)
    a = (db.query(Analysis).filter_by(kind="explain", owner_id=user.id)
         .filter(Analysis.title.like(f"%model #{m.id}")).order_by(Analysis.id.desc()).first())
    return {"id": a.id, "result": a.result, "created_at": a.created_at} if a else None


def _training_frame(db, user, m: MLModel):
    if not m.dataset_id:
        return None
    ds = get_dataset(db, user, m.dataset_id)
    return load_frame(get_version(db, ds, m.dataset_version).path)


class ExplainLocalIn(BaseModel):
    model_id: int
    row_index: int | None = None
    row: dict | None = None
    method: str = "shap"


@router.post("/explain/local")
def explain_local(body: ExplainLocalIn, db: Session = DB, user: User = CurrentUser):
    m = _get_model(db, user, body.model_id)
    if m.task == "clustering":
        raise HTTPException(400, "Local explanations require a supervised model")
    if body.method not in ("shap", "lime"):
        raise HTTPException(400, "method must be shap or lime")
    ref = _training_frame(db, user, m)
    if ref is None:
        raise HTTPException(400, "Training data is unavailable")
    if body.row is None:
        if body.row_index is None or not 0 <= body.row_index < len(ref):
            raise HTTPException(400, f"row_index must be between 0 and {len(ref) - 1}")
    r = explain.local_explanation(automl.load(m.path), ref, body.row if body.row is not None else body.row_index, ref,
                                  body.method)
    if body.row_index is not None and body.row is None and m.target in ref:
        r["actual"] = jsonable(ref.iloc[body.row_index][m.target])
    r["row"] = jsonable(ref.iloc[body.row_index][m.features].to_dict()) if body.row is None else body.row
    return r


class BiasIn(BaseModel):
    model_id: int
    attribute: str | None = None


@router.post("/explain/bias")
def bias(body: BiasIn, db: Session = DB, user: User = CurrentUser):
    m = _get_model(db, user, body.model_id)
    if m.task == "clustering":
        raise HTTPException(400, "Bias audit requires a supervised model")
    ref = _training_frame(db, user, m)
    if body.attribute and body.attribute not in ref:
        raise HTTPException(400, "Attribute not found")
    return explain.bias_report(automl.load(m.path), ref, body.attribute)


# ---------------------------------------------------------------- what-if

class ScenarioIn(BaseModel):
    model_id: int
    dataset_id: int | None = None
    version: int | None = None
    scenarios: list[dict]


@router.post("/whatif/simulate")
def simulate(body: ScenarioIn, db: Session = DB, user: User = CurrentUser):
    m = _get_model(db, user, body.model_id)
    if body.dataset_id:
        ds, dv, df = load_dataset(db, user, body.dataset_id, body.version)
    else:
        df = _training_frame(db, user, m)
        ds = None
    for sc in body.scenarios:
        for ch in sc.get("changes", []):
            if ch.get("feature") not in m.features:
                raise HTTPException(400, f"'{ch.get('feature')}' is not a model feature")
    try:
        r = whatif.simulate(automl.load(m.path), m.details.get("baseline", {}), df, body.scenarios)
    except ValueError as e:
        raise HTTPException(400, str(e))
    a = persist.save_analysis(db, user.id, m.dataset_id, m.dataset_version, "whatif", f"What-if — model #{m.id}",
                              body.model_dump(), r)
    return {"analysis_id": a.id, **r}


class SensitivityIn(BaseModel):
    model_id: int
    feature: str
    low: float = -30
    high: float = 30


@router.post("/whatif/sensitivity")
def sensitivity(body: SensitivityIn, db: Session = DB, user: User = CurrentUser):
    m = _get_model(db, user, body.model_id)
    df = _training_frame(db, user, m)
    if body.feature not in m.features or not pd.api.types.is_numeric_dtype(df[body.feature]):
        raise HTTPException(400, "Choose a numeric model feature")
    return whatif.sensitivity(automl.load(m.path), df.sample(min(len(df), 5000), random_state=0), body.feature,
                              body.low, body.high)


# ---------------------------------------------------------------- monitoring

class MonitorIn(BaseModel):
    model_id: int
    dataset_id: int
    version: int | None = None


@router.post("/monitoring/model")
def monitor_model(body: MonitorIn, db: Session = DB, user: User = CurrentUser):
    _get_model(db, user, body.model_id)
    load_dataset(db, user, body.dataset_id, body.version)
    j = jobs.submit("monitor_model", user.id, body.model_dump())
    return {"job_id": j.id, "status": j.status}


class QualityIn(BaseModel):
    dataset_id: int
    version: int | None = None


@router.post("/monitoring/quality")
def monitor_quality(body: QualityIn, db: Session = DB, user: User = CurrentUser):
    ds, dv, df = load_dataset(db, user, body.dataset_id, body.version)
    prev = None
    earlier = [v for v in ds.versions if v.version < dv.version]
    if earlier:
        prev = load_frame(earlier[-1].path)
    r = monitoring.check_quality(df, prev)
    rec = MonitoringRecord(owner_id=user.id, dataset_id=ds.id, kind="data_quality", status=r["status"],
                           summary=f"{ds.name} v{dv.version}: {r['summary']}", details=r)
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return {"record_id": rec.id, **r}


@router.get("/monitoring/records")
def records(model_id: int | None = None, dataset_id: int | None = None, status: str | None = None,
            limit: int = 100, db: Session = DB, user: User = CurrentUser):
    q = db.query(MonitoringRecord)
    if user.role != "admin":
        q = q.filter_by(owner_id=user.id)
    if model_id:
        q = q.filter_by(model_id=model_id)
    if dataset_id:
        q = q.filter_by(dataset_id=dataset_id)
    if status:
        q = q.filter_by(status=status)
    return [{"id": r.id, "model_id": r.model_id, "dataset_id": r.dataset_id, "kind": r.kind, "status": r.status,
             "summary": r.summary, "created_at": r.created_at,
             "details": r.details} for r in q.order_by(MonitoringRecord.id.desc()).limit(limit).all()]
