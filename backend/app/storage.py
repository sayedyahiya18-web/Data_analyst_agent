"""Dataset persistence. Each dataset version is stored as an immutable Parquet file."""
import threading
import uuid
from collections import OrderedDict
from pathlib import Path

import pandas as pd
from fastapi import HTTPException
from sqlalchemy.orm import Session

from .config import get_settings
from .models import Dataset, DatasetVersion, User
from .security import can_read_dataset, can_write_dataset

settings = get_settings()

_CACHE: "OrderedDict[str, pd.DataFrame]" = OrderedDict()
_CACHE_LOCK = threading.Lock()
_CACHE_MAX = 8


def _sanitize_for_parquet(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c) for c in df.columns]
    for c in df.columns:
        if df[c].dtype == object:
            # Mixed-type object columns break Arrow; normalise to string while keeping nulls.
            types = {type(v) for v in df[c].dropna().head(1000)}
            if len(types) > 1 or (types and not types <= {str}):
                df[c] = df[c].map(lambda v: v if v is None or (isinstance(v, float) and pd.isna(v)) else str(v))
    return df


def save_frame(df: pd.DataFrame) -> tuple[str, int]:
    path = settings.data_dir / "datasets" / f"{uuid.uuid4().hex}.parquet"
    _sanitize_for_parquet(df).to_parquet(path, index=False)
    return str(path), path.stat().st_size


def load_frame(path: str) -> pd.DataFrame:
    with _CACHE_LOCK:
        if path in _CACHE:
            _CACHE.move_to_end(path)
            return _CACHE[path].copy()
    df = pd.read_parquet(path)
    with _CACHE_LOCK:
        _CACHE[path] = df
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return df.copy()


def get_dataset(db: Session, user: User, dataset_id: int, write: bool = False) -> Dataset:
    ds = db.get(Dataset, dataset_id)
    if not ds:
        raise HTTPException(404, "Dataset not found")
    if not (can_write_dataset(user, ds) if write else can_read_dataset(user, ds)):
        raise HTTPException(403, "You do not have access to this dataset")
    return ds


def get_version(db: Session, ds: Dataset, version: int | None = None) -> DatasetVersion:
    v = version or ds.current_version
    dv = db.query(DatasetVersion).filter_by(dataset_id=ds.id, version=v).first()
    if not dv:
        raise HTTPException(404, f"Version {v} not found")
    return dv


def load_dataset(db: Session, user: User, dataset_id: int, version: int | None = None
                 ) -> tuple[Dataset, DatasetVersion, pd.DataFrame]:
    ds = get_dataset(db, user, dataset_id)
    dv = get_version(db, ds, version)
    if not Path(dv.path).exists():
        raise HTTPException(410, "Dataset file is missing from storage")
    return ds, dv, load_frame(dv.path)
