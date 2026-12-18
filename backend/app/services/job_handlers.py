"""Long-running operations executed as background jobs (thread pool or Celery)."""
from ..db import SessionLocal
from ..jobs import register
from ..models import Dataset, MLModel, MonitoringRecord
from ..storage import get_version, load_frame
from . import automl, eda, explain, monitoring, persist, predictive


def _load(dataset_id: int, version: int | None):
    with SessionLocal() as db:
        ds = db.get(Dataset, dataset_id)
        if not ds:
            raise ValueError("Dataset not found")
        dv = get_version(db, ds, version)
        return ds.id, ds.name, dv.version, load_frame(dv.path)


@register("train_model")
def train_model(params: dict, owner_id: int, progress) -> dict:
    did, name, ver, df = _load(params["dataset_id"], params.get("version"))
    progress(0.02, "Preparing data")
    r = automl.train(df, params.get("target"), features=params.get("features"), task=params.get("task"),
                     algorithms=params.get("algorithms"), tune=params.get("tune", True),
                     test_size=params.get("test_size", 0.2), cv_folds=params.get("cv_folds", 5), progress=progress,
                     n_clusters=params.get("n_clusters"))
    with SessionLocal() as db:
        m = persist.save_model(db, owner_id, did, ver, r, params.get("name"))
    _mlflow_log(r, m.id)
    return {"model_id": m.id, "algorithm": r["algorithm"], "metrics": r["metrics"]}


def _mlflow_log(r: dict, model_id: int):
    from ..config import get_settings
    uri = get_settings().mlflow_tracking_uri
    if not uri:
        return
    try:
        import mlflow
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("adip-automl")
        with mlflow.start_run(run_name=f"model-{model_id}-{r['algorithm']}"):
            mlflow.log_params({"task": r["task"], "target": r["target"], "algorithm": r["algorithm"],
                               **{k: str(v) for k, v in (r.get("best_params") or {}).items()}})
            mlflow.log_metrics({k: float(v) for k, v in r["metrics"].items() if isinstance(v, (int, float))})
            mlflow.log_artifact(r["path"])
    except Exception:  # noqa: BLE001 - tracking is optional and must not fail training
        pass


@register("eda")
def run_eda(params: dict, owner_id: int, progress) -> dict:
    did, name, ver, df = _load(params["dataset_id"], params.get("version"))
    progress(0.1, "Computing statistics and charts")
    r = eda.run(df)
    with SessionLocal() as db:
        a = persist.save_analysis(db, owner_id, did, ver, "eda", f"EDA — {name} v{ver}", params, r)
    return {"analysis_id": a.id}


@register("forecast")
def run_forecast(params: dict, owner_id: int, progress) -> dict:
    did, name, ver, df = _load(params["dataset_id"], params.get("version"))
    progress(0.1, "Fitting and backtesting forecast models")
    r = predictive.forecast(df, params["date_col"], params["value_col"], int(params.get("horizon", 12)),
                            params.get("freq"), params.get("agg", "sum"), float(params.get("alpha", 0.05)))
    with SessionLocal() as db:
        a = persist.save_analysis(db, owner_id, did, ver, "forecast", f"Forecast of {params['value_col']}", params, r)
    return {"analysis_id": a.id}


@register("explain_global")
def run_explain(params: dict, owner_id: int, progress) -> dict:
    with SessionLocal() as db:
        m = db.get(MLModel, params["model_id"])
        mid, did, ver, path = m.id, m.dataset_id, m.dataset_version, m.path
    _, _, _, df = _load(did, ver)
    progress(0.1, "Computing SHAP values")
    bundle = automl.load(path)
    r = explain.global_explanation(bundle, df, n=int(params.get("n", 400)), class_index=params.get("class_index"))
    with SessionLocal() as db:
        a = persist.save_analysis(db, owner_id, did, ver, "explain", f"Global SHAP — model #{mid}", params, r)
    return {"analysis_id": a.id}


@register("monitor_model")
def run_monitor(params: dict, owner_id: int, progress) -> dict:
    with SessionLocal() as db:
        m = db.get(MLModel, params["model_id"])
    _, _, _, df = _load(params["dataset_id"], params.get("version"))
    progress(0.2, "Comparing distributions with training baseline")
    r = monitoring.check_model(m, automl.load(m.path), df)
    with SessionLocal() as db:
        rec = MonitoringRecord(owner_id=owner_id, model_id=m.id, dataset_id=params["dataset_id"], kind="drift",
                               status=r["status"], summary=r["summary"], details=r)
        db.add(rec)
        db.commit()
        db.refresh(rec)
    return {"record_id": rec.id, "status": r["status"]}


@register("agent_run")
def run_agents(params: dict, owner_id: int, progress) -> dict:
    from ..agents.orchestrator import run_workflow
    return run_workflow(params, owner_id, progress)
