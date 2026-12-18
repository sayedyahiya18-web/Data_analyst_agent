"""Shared helpers: JSON-safe conversion and column-type helpers."""
import math
from datetime import date, datetime

import numpy as np
import pandas as pd


def jsonable(obj):
    """Recursively convert numpy/pandas objects to JSON-safe Python values (NaN/inf -> None)."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return None if pd.isna(obj) else obj.isoformat()
    if isinstance(obj, (pd.Timedelta,)):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [jsonable(v) for v in obj.tolist()]
    if isinstance(obj, pd.Series):
        return [jsonable(v) for v in obj.tolist()]
    if isinstance(obj, pd.DataFrame):
        return df_records(obj)
    if obj is pd.NA or obj is pd.NaT:
        return None
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    return str(obj)


def df_records(df: pd.DataFrame, limit: int | None = None) -> dict:
    """Serialize a DataFrame to {columns, rows} for table display."""
    d = df.head(limit) if limit else df
    return {
        "columns": [str(c) for c in d.columns],
        "rows": [[jsonable(v) for v in row] for row in d.itertuples(index=False, name=None)],
        "total_rows": int(len(df)),
    }


def numeric_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]


def categorical_cols(df: pd.DataFrame, max_unique: int = 50) -> list[str]:
    out = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_bool_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype):
            out.append(c)
        elif (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)) and s.nunique(dropna=True) <= max_unique:
            out.append(c)
    return out


def datetime_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]


def fmt(x, digits: int = 3) -> str:
    """Human-readable number formatting for narrative text."""
    if x is None:
        return "n/a"
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if math.isnan(x):
        return "n/a"
    ax = abs(x)
    if ax >= 1e9:
        return f"{x / 1e9:.2f}B"
    if ax >= 1e6:
        return f"{x / 1e6:.2f}M"
    if ax >= 1e4:
        return f"{x:,.0f}"
    if ax >= 1 or ax == 0:
        return f"{x:,.{min(digits, 2)}f}".rstrip("0").rstrip(".") if ax < 1000 else f"{x:,.1f}"
    return f"{x:.{digits}g}"
