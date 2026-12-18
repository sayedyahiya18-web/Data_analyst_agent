"""Persistence helpers shared by API routes, job handlers and agents."""
import pandas as pd
from sqlalchemy.orm import Session

from ..models import Analysis, Dataset, DatasetVersion, MLModel
from ..storage import save_frame
from ..utils import jsonable
from .ingestion import schema


def save_analysis(db: Session, owner_id: int, dataset_id: int | None, version: int | None, kind: str, title: str,
                  params: dict, result: dict) -> Analysis:
    a = Analysis(owner_id=owner_id, dataset_id=dataset_id, dataset_version=version, kind=kind, title=title[:500],
                 params=jsonable(params), result=jsonable(result))
    db.add(a)
    db.commit()
    db.refresh(a)
    return a


def create_dataset(db: Session, owner_id: int, name: str, df: pd.DataFrame, source_type: str, source_detail: dict,
                   description: str = "", note: str = "Initial import") -> Dataset:
    path, size = save_frame(df)
    ds = Dataset(owner_id=owner_id, name=name, description=description, source_type=source_type,
                 source_detail=jsonable(source_detail), current_version=1)
    db.add(ds)
    db.flush()
    db.add(DatasetVersion(dataset_id=ds.id, version=1, path=path, n_rows=len(df), n_cols=df.shape[1],
                          size_bytes=size, schema=schema(df), note=note, operations=[]))
    db.commit()
    db.refresh(ds)
    return ds


def add_version(db: Session, ds: Dataset, df: pd.DataFrame, note: str, operations: list, approved: bool
                ) -> DatasetVersion:
    path, size = save_frame(df)
    last = max((v.version for v in ds.versions), default=0)
    dv = DatasetVersion(dataset_id=ds.id, version=last + 1, path=path, n_rows=len(df), n_cols=df.shape[1],
                        size_bytes=size, schema=schema(df), note=note, operations=jsonable(operations),
                        approved=approved)
    db.add(dv)
    if approved:
        ds.current_version = dv.version
    db.commit()
    db.refresh(dv)
    return dv


def save_model(db: Session, owner_id: int, dataset_id: int | None, version: int | None, result: dict,
               name: str | None = None) -> MLModel:
    prev = db.query(MLModel).filter_by(owner_id=owner_id, dataset_id=dataset_id, target=result["target"],
                                       task=result["task"]).count()
    m = MLModel(
        owner_id=owner_id, dataset_id=dataset_id, dataset_version=version,
        name=name or f"{result['task'].title()} — {result['target'] or 'segments'}", task=result["task"],
        target=result["target"], features=result["features"], algorithm=result["algorithm"], version=prev + 1,
        metrics=result["metrics"], leaderboard=result["leaderboard"], path=result["path"],
        details=jsonable({k: result.get(k) for k in (
            "best_params", "validation", "scoring", "importance", "charts", "classes", "baseline",
            "train_prediction_dist", "excluded_features", "documentation", "notes", "n_train", "n_test",
            "cluster_profiles", "cluster_descriptions", "test_predictions", "train_seconds", "time_col")}))
    db.add(m)
    db.commit()
    db.refresh(m)
    return m
