"""Data ingestion: file parsing, schema/type detection, database & API connectors, merging."""
import io
import json
import re
import warnings
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from ..utils import jsonable

SUPPORTED = {".csv", ".tsv", ".txt", ".xlsx", ".xls", ".json", ".parquet"}
_BOOL_MAP = {"true": True, "false": False, "yes": True, "no": False, "y": True, "n": False, "t": True, "f": False}
_DATE_HINT = re.compile(r"(date|time|day|month|year|period|timestamp|_at$|_on$)", re.I)


# ---------------------------------------------------------------- parsing

def read_file(filename: str, data: bytes, sheet: str | int | None = None) -> pd.DataFrame:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED))}")
    if ext in {".csv", ".tsv", ".txt"}:
        return _read_csv(data, sep="\t" if ext == ".tsv" else None)
    if ext in {".xlsx", ".xls"}:
        return pd.read_excel(io.BytesIO(data), sheet_name=sheet if sheet is not None else 0,
                             engine="openpyxl" if ext == ".xlsx" else "xlrd")
    if ext == ".parquet":
        return pd.read_parquet(io.BytesIO(data))
    return _read_json(data)


def _read_csv(data: bytes, sep: str | None) -> pd.DataFrame:
    # Large files: Polars' multithreaded reader is significantly faster.
    if len(data) > 50_000_000 and sep in (None, ","):
        try:
            import polars as pl
            return pl.read_csv(io.BytesIO(data), infer_schema_length=10000, try_parse_dates=True).to_pandas()
        except Exception:  # noqa: BLE001 - fall back to pandas
            pass
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(data), sep=sep, engine="python" if sep is None else "c", encoding=enc,
                               low_memory=False) if sep else \
                pd.read_csv(io.BytesIO(data), sep=None, engine="python", encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode the file. Please save it as UTF-8.")


def _read_json(data: bytes) -> pd.DataFrame:
    text = data.decode("utf-8-sig")
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return pd.read_json(io.StringIO(text), lines=True)  # JSON Lines
    return records_to_frame(obj)


def records_to_frame(obj, record_path: str | None = None) -> pd.DataFrame:
    if record_path:
        for key in record_path.split("."):
            obj = obj[key]
    if isinstance(obj, dict):
        # Find the first list-of-records value (common API envelope: {"data": [...]})
        lists = [v for v in obj.values() if isinstance(v, list) and v and isinstance(v[0], dict)]
        obj = lists[0] if lists else [obj]
    if not isinstance(obj, list):
        raise ValueError("JSON must contain a list of records")
    return pd.json_normalize(obj)


# ---------------------------------------------------------------- type detection

def infer_types(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Convert object columns to better types when the evidence is strong. Returns (df, conversions)."""
    df = df.copy()
    df.columns = _dedupe([str(c).strip() for c in df.columns])
    conversions = []
    for c in df.columns:
        s = df[c]
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            continue
        nn = s.dropna()
        if nn.empty:
            continue
        sv = nn.astype(str).str.strip()
        low = sv.str.lower()
        if low.isin(_BOOL_MAP).all() and low.nunique() <= 2:
            df[c] = s.map(lambda v: _BOOL_MAP.get(str(v).strip().lower()) if pd.notna(v) else None).astype("boolean")
            conversions.append({"column": c, "to": "boolean"})
            continue
        cleaned = sv.str.replace(r"^[\$€£¥]|[,\s]|%$", "", regex=True)
        num = pd.to_numeric(cleaned, errors="coerce")
        if num.notna().mean() >= 0.95:
            full = pd.to_numeric(s.astype(str).str.strip().str.replace(r"^[\$€£¥]|[,\s]|%$", "", regex=True),
                                 errors="coerce")
            full[s.isna()] = np.nan
            df[c] = full
            conversions.append({"column": c, "to": "numeric", "unparsed": int(num.isna().sum())})
            continue
        if _DATE_HINT.search(c) or sv.str.match(r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}").mean() > 0.8:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                dt = pd.to_datetime(sv, errors="coerce", format="mixed")
            if dt.notna().mean() >= 0.9:
                df[c] = pd.to_datetime(s, errors="coerce", format="mixed")
                conversions.append({"column": c, "to": "datetime", "unparsed": int(dt.isna().sum())})
    return df, conversions


def _dedupe(cols: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for c in cols:
        c = c or "unnamed"
        if c in seen:
            seen[c] += 1
            out.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 0
            out.append(c)
    return out


def semantic_type(s: pd.Series) -> str:
    n = len(s)
    nunique = s.nunique(dropna=True)
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if pd.api.types.is_numeric_dtype(s):
        if pd.api.types.is_integer_dtype(s) and n > 20 and nunique == n and _ID_NAME.search(str(s.name)):
            return "identifier"
        if nunique <= 2:
            return "binary"
        return "numeric"
    if nunique <= max(20, int(0.05 * n)) or nunique <= 50:
        return "categorical"
    if n > 20 and nunique / max(n, 1) > 0.95 and s.dropna().astype(str).str.len().mean() < 40:
        return "identifier"
    return "text"


_ID_NAME = re.compile(r"(^id$|_id$|^id_|uuid|key$|number$|^no$|code$)", re.I)


def schema(df: pd.DataFrame) -> list[dict]:
    out = []
    n = len(df)
    for c in df.columns:
        s = df[c]
        miss = int(s.isna().sum())
        info = {
            "name": str(c), "dtype": str(s.dtype), "semantic_type": semantic_type(s),
            "missing": miss, "missing_pct": round(100 * miss / n, 2) if n else 0.0,
            "unique": int(s.nunique(dropna=True)),
            "sample": jsonable(s.dropna().head(3).tolist()),
        }
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            info.update(min=jsonable(s.min()), max=jsonable(s.max()), mean=jsonable(s.mean()))
        elif pd.api.types.is_datetime64_any_dtype(s):
            info.update(min=jsonable(s.min()), max=jsonable(s.max()))
        out.append(info)
    return out


# ---------------------------------------------------------------- connectors

def _sqlalchemy_url(kind: str, url: str) -> str:
    if kind == "postgresql" and url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    if kind == "mysql" and url.startswith("mysql://"):
        url = "mysql+pymysql://" + url[len("mysql://"):]
    return url


def sql_list_tables(kind: str, url: str) -> list[str]:
    from sqlalchemy import create_engine, inspect
    eng = create_engine(_sqlalchemy_url(kind, url))
    try:
        insp = inspect(eng)
        return sorted(insp.get_table_names() + insp.get_view_names())
    finally:
        eng.dispose()


_READ_ONLY = re.compile(r"^\s*(select|with)\b", re.I)
_FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|truncate|grant|revoke|merge|call|exec)\b", re.I)


def sql_read(kind: str, url: str, table: str | None = None, query: str | None = None, limit: int = 1_000_000
             ) -> pd.DataFrame:
    from sqlalchemy import create_engine, text
    if query:
        if not _READ_ONLY.match(query) or _FORBIDDEN.search(query) or ";" in query.strip().rstrip(";"):
            raise ValueError("Only single read-only SELECT queries are allowed on external databases")
        sql = query.strip().rstrip(";")
    elif table:
        if not re.fullmatch(r"[A-Za-z0-9_.\"`]+", table):
            raise ValueError("Invalid table name")
        sql = f"SELECT * FROM {table}"
    else:
        raise ValueError("Provide a table or a query")
    eng = create_engine(_sqlalchemy_url(kind, url))
    try:
        with eng.connect() as conn:
            return pd.read_sql(text(f"SELECT * FROM ({sql}) AS q LIMIT {int(limit)}"), conn)
    finally:
        eng.dispose()


def mongo_list_collections(url: str, database: str) -> list[str]:
    from pymongo import MongoClient
    with MongoClient(url, serverSelectionTimeoutMS=5000) as client:
        return sorted(client[database].list_collection_names())


def mongo_read(url: str, database: str, collection: str, filter_json: str | None = None, limit: int = 200_000
               ) -> pd.DataFrame:
    from pymongo import MongoClient
    flt = json.loads(filter_json) if filter_json else {}
    with MongoClient(url, serverSelectionTimeoutMS=5000) as client:
        docs = list(client[database][collection].find(flt).limit(limit))
    for d in docs:
        d["_id"] = str(d.get("_id"))
    return pd.json_normalize(docs)


def api_read(url: str, headers: dict | None = None, params: dict | None = None, record_path: str | None = None
             ) -> pd.DataFrame:
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError("Only http(s) URLs are supported")
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        r = client.get(url, headers=headers or {}, params=params or {})
        r.raise_for_status()
        if len(r.content) > 200_000_000:
            raise ValueError("API response too large")
        ctype = r.headers.get("content-type", "")
        if "csv" in ctype:
            return _read_csv(r.content, None)
        return records_to_frame(r.json(), record_path)


# ---------------------------------------------------------------- merging

def merge_frames(left: pd.DataFrame, right: pd.DataFrame, how: str, left_on: list[str] | None,
                 right_on: list[str] | None) -> pd.DataFrame:
    if how == "concat":
        return pd.concat([left, right], ignore_index=True, sort=False)
    if how not in {"inner", "left", "right", "outer"}:
        raise ValueError("how must be one of inner, left, right, outer, concat")
    if not left_on or not right_on or len(left_on) != len(right_on):
        raise ValueError("Provide matching join keys for both datasets")
    for c in left_on:
        if c not in left.columns:
            raise ValueError(f"Column '{c}' not in left dataset")
    for c in right_on:
        if c not in right.columns:
            raise ValueError(f"Column '{c}' not in right dataset")
    return left.merge(right, how=how, left_on=left_on, right_on=right_on, suffixes=("", "_right"))
