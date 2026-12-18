from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .. import jobs
from ..models import Analysis, User
from ..security import audit
from ..services import insights, persist
from ..services import statistics as stats_svc
from ..storage import load_dataset
from .deps import DB, Analyst, CurrentUser, Session

router = APIRouter(prefix="/api", tags=["analysis"])


def _job_out(j):
    return {"job_id": j.id, "status": j.status, "kind": j.kind}


class VersionIn(BaseModel):
    version: int | None = None


# ---------------------------------------------------------------- EDA

@router.post("/eda/{dataset_id}/run")
def run_eda(dataset_id: int, body: VersionIn, db: Session = DB, user: User = Analyst):
    load_dataset(db, user, dataset_id, body.version)  # access check
    return _job_out(jobs.submit("eda", user.id, {"dataset_id": dataset_id, "version": body.version}))


@router.get("/eda/{dataset_id}/latest")
def latest_eda(dataset_id: int, version: int | None = None, db: Session = DB, user: User = CurrentUser):
    ds, dv, _ = load_dataset(db, user, dataset_id, version)
    a = (db.query(Analysis).filter_by(dataset_id=ds.id, dataset_version=dv.version, kind="eda")
         .order_by(Analysis.id.desc()).first())
    if not a:
        return None
    return {"id": a.id, "created_at": a.created_at, "version": a.dataset_version, "result": a.result}


# ---------------------------------------------------------------- statistics

@router.get("/stats/catalog")
def catalog():
    return stats_svc.TEST_CATALOG


class RecommendIn(BaseModel):
    variables: list[str]
    question: str = ""
    version: int | None = None


@router.post("/stats/{dataset_id}/recommend")
def recommend(dataset_id: int, body: RecommendIn, db: Session = DB, user: User = CurrentUser):
    _, _, df = load_dataset(db, user, dataset_id, body.version)
    missing = [v for v in body.variables if v not in df]
    if missing:
        raise HTTPException(400, f"Unknown columns: {missing}")
    return stats_svc.recommend(df, body.variables, body.question)


class TestIn(BaseModel):
    test: str
    params: dict
    version: int | None = None


@router.post("/stats/{dataset_id}/run")
def run_test(dataset_id: int, body: TestIn, db: Session = DB, user: User = CurrentUser):
    ds, dv, df = load_dataset(db, user, dataset_id, body.version)
    for k, v in body.params.items():
        if k in ("value", "group", "a", "b", "x", "y", "target", "metric", "strata") and isinstance(v, str) and v not in df:
            raise HTTPException(400, f"Column '{v}' not found")
    r = stats_svc.run(df, body.test, body.params)
    a = persist.save_analysis(db, user.id, ds.id, dv.version, "stats", r.get("test", body.test),
                              {"test": body.test, **body.params}, r)
    return {"analysis_id": a.id, **r}


# ---------------------------------------------------------------- insights

class InsightsIn(BaseModel):
    metric: str | None = None
    date_col: str | None = None
    dimensions: list[str] | None = None
    version: int | None = None


@router.post("/insights/{dataset_id}/run")
def run_insights(dataset_id: int, body: InsightsIn, db: Session = DB, user: User = CurrentUser):
    ds, dv, df = load_dataset(db, user, dataset_id, body.version)
    for c in [body.metric, body.date_col, *(body.dimensions or [])]:
        if c and c not in df:
            raise HTTPException(400, f"Column '{c}' not found")
    r = insights.run(df, body.metric, body.date_col, body.dimensions)
    a = persist.save_analysis(db, user.id, ds.id, dv.version, "insights", f"Insights on {r['metric']}",
                              body.model_dump(), r)
    audit(db, user, "insights.run", str(ds.id))
    return {"analysis_id": a.id, **r}
