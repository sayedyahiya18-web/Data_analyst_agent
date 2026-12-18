"""Data-quality assessment and non-destructive cleaning.

`assess` inspects a frame and returns issues plus a recommended plan; `apply_plan` executes
a list of operations on a *copy* and logs every change. Persisting the result as a new
dataset version (pending approval) is handled by the API layer.
"""
import difflib

import numpy as np
import pandas as pd

from ..utils import categorical_cols, fmt, jsonable, numeric_cols
from .ingestion import schema, semantic_type


# ---------------------------------------------------------------- assessment

def assess(df: pd.DataFrame) -> dict:
    n = len(df)
    issues: list[dict] = []
    plan: list[dict] = []

    dup = int(df.duplicated().sum())
    if dup:
        issues.append(_issue("duplicates", None, "high" if dup / max(n, 1) > 0.05 else "medium",
                             f"{dup:,} fully duplicated rows ({100 * dup / n:.1f}%).", count=dup))
        plan.append({"op": "drop_duplicates"})

    for c in df.columns:
        s = df[c]
        sem = semantic_type(s)
        miss = int(s.isna().sum())
        if miss:
            pct = 100 * miss / n
            sev = "high" if pct > 30 else "medium" if pct > 5 else "low"
            issues.append(_issue("missing", c, sev, f"{miss:,} missing values ({pct:.1f}%).", count=miss, pct=pct))
            if pct > 60:
                plan.append({"op": "drop_column", "column": c, "reason": f"{pct:.0f}% missing"})
            elif sem in ("numeric",):
                skew = s.skew()
                strategy = "median" if pd.notna(skew) and abs(skew) > 1 else "mean"
                plan.append({"op": "impute", "column": c, "strategy": strategy,
                             "reason": "skewed distribution" if strategy == "median" else "approximately symmetric"})
            elif pd.api.types.is_datetime64_any_dtype(s):
                plan.append({"op": "impute", "column": c, "strategy": "ffill"})
            else:
                plan.append({"op": "impute", "column": c, "strategy": "mode"})

        if s.nunique(dropna=True) <= 1 and n > 1:
            issues.append(_issue("constant", c, "low", "Column has a single distinct value and carries no information."))

        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            nn = s.dropna().astype(str)
            if nn.empty:
                continue
            ws = int((nn != nn.str.strip()).sum())
            if ws:
                issues.append(_issue("formatting", c, "low", f"{ws:,} values have leading/trailing whitespace.",
                                     count=ws))
                plan.append({"op": "trim_whitespace", "column": c})
            num = pd.to_numeric(nn.str.replace(r"[,\s$€£%]", "", regex=True), errors="coerce")
            ratio = num.notna().mean()
            if 0.8 <= ratio < 1.0:
                bad = nn[num.isna()].unique()[:5].tolist()
                issues.append(_issue("type", c, "medium",
                                     f"{100 * ratio:.0f}% of values are numeric; non-numeric examples: {bad}.",
                                     examples=bad))
                plan.append({"op": "convert_type", "column": c, "to": "numeric"})
            if sem == "categorical":
                variants = _case_variants(nn)
                if variants:
                    issues.append(_issue("inconsistent_categories", c, "medium",
                                         f"Inconsistent spelling/case of categories: {variants[:4]}.",
                                         groups=variants))
                    plan.append({"op": "standardize_case", "column": c, "case": "title"})
                typos = _near_duplicates(nn)
                if typos:
                    issues.append(_issue("possible_typos", c, "low",
                                         f"Possibly mistyped categories: {typos[:4]}.", pairs=typos))
                    plan.append({"op": "map_values", "column": c,
                                 "mapping": {rare: common for rare, common in typos}})

    for c in numeric_cols(df):
        s = df[c].dropna()
        if len(s) < 10:
            continue
        neg = int((s < 0).sum())
        if 0 < neg <= 0.02 * len(s) and _looks_nonnegative(c):
            issues.append(_issue("invalid", c, "medium", f"{neg:,} negative values in a column that is otherwise "
                                                         f"non-negative.", count=neg))
            plan.append({"op": "invalid_to_null", "column": c, "rule": "negative"})
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr > 0:
            lo, hi = q1 - 3 * iqr, q3 + 3 * iqr
            out = int(((s < lo) | (s > hi)).sum())
            if out:
                issues.append(_issue("outliers", c, "low" if out / len(s) < 0.01 else "medium",
                                     f"{out:,} extreme outliers outside [{fmt(lo)}, {fmt(hi)}] (3×IQR).",
                                     count=out, bounds=[lo, hi]))
                plan.append({"op": "handle_outliers", "column": c, "method": "iqr", "action": "clip", "k": 3})

    return jsonable({"score": quality_score(df, issues), "n_rows": n, "n_cols": df.shape[1],
                     "issues": issues, "recommended_plan": plan, "schema": schema(df)})


def _issue(kind, column, severity, message, **extra):
    return {"type": kind, "column": column, "severity": severity, "message": message, **extra}


_NONNEG_HINTS = ("price", "amount", "qty", "quantity", "age", "count", "revenue", "sales", "cost", "units",
                 "income", "spend", "weight", "height", "duration", "tenure")


def _looks_nonnegative(name: str) -> bool:
    n = name.lower()
    return any(h in n for h in _NONNEG_HINTS)


def _case_variants(s: pd.Series) -> list[list[str]]:
    vals = s.unique()
    groups: dict[str, list[str]] = {}
    for v in vals:
        groups.setdefault(v.strip().lower(), []).append(v)
    return [sorted(g) for g in groups.values() if len(g) > 1]


def _near_duplicates(s: pd.Series) -> list[tuple[str, str]]:
    counts = s.str.strip().value_counts()
    if len(counts) > 60 or len(counts) < 3:
        return []
    out = []
    labels = counts.index.tolist()
    for rare in labels[::-1]:
        if counts[rare] > 0.02 * counts.sum():
            continue
        others = [l for l in labels if l != rare and counts[l] >= 5 * counts[rare]]
        m = difflib.get_close_matches(rare, others, n=1, cutoff=0.8)
        if m and m[0].lower() != rare.lower():
            out.append((rare, m[0]))
    return out


def quality_score(df: pd.DataFrame, issues: list[dict]) -> float:
    n, m = df.shape
    if n == 0 or m == 0:
        return 0.0
    completeness = 1 - df.isna().sum().sum() / (n * m)
    uniqueness = 1 - df.duplicated().sum() / n
    penalty = sum({"high": 4, "medium": 2, "low": 0.5}[i["severity"]] for i in issues
                  if i["type"] not in ("missing", "duplicates"))
    score = 100 * (0.6 * completeness + 0.25 * uniqueness + 0.15) - min(penalty, 25)
    return round(max(0.0, min(100.0, score)), 1)


# ---------------------------------------------------------------- operations

def apply_plan(df: pd.DataFrame, plan: list[dict]) -> tuple[pd.DataFrame, list[dict]]:
    out = df.copy()
    log = []
    for step in plan:
        op = step.get("op")
        fn = OPS.get(op)
        if fn is None:
            raise ValueError(f"Unknown cleaning operation '{op}'")
        col = step.get("column")
        if col is not None and col not in out.columns:
            log.append({**step, "status": "skipped", "detail": f"column '{col}' not found"})
            continue
        before_rows = len(out)
        out, detail = fn(out, step)
        log.append({**step, "status": "applied", "detail": detail, "rows_before": before_rows, "rows_after": len(out)})
    return out, jsonable(log)


def _drop_duplicates(df, step):
    subset = step.get("columns") or None
    n = len(df)
    df = df.drop_duplicates(subset=subset).reset_index(drop=True)
    return df, f"removed {n - len(df):,} duplicate rows"


def _drop_column(df, step):
    return df.drop(columns=[step["column"]]), f"dropped column {step['column']}"


def _impute(df, step):
    c, strategy = step["column"], step.get("strategy", "median")
    miss = int(df[c].isna().sum())
    if strategy == "drop_rows":
        df = df[df[c].notna()].reset_index(drop=True)
        return df, f"dropped {miss:,} rows with missing {c}"
    if strategy in ("mean", "median"):
        val = getattr(pd.to_numeric(df[c], errors="coerce"), strategy)()
    elif strategy == "mode":
        mode = df[c].mode(dropna=True)
        val = mode.iloc[0] if len(mode) else None
    elif strategy == "constant":
        val = step.get("value")
    elif strategy in ("ffill", "bfill"):
        df[c] = df[c].ffill() if strategy == "ffill" else df[c].bfill()
        return df, f"{strategy} filled {miss:,} values"
    elif strategy == "interpolate":
        df[c] = pd.to_numeric(df[c], errors="coerce").interpolate(limit_direction="both")
        return df, f"interpolated {miss:,} values"
    else:
        raise ValueError(f"Unknown impute strategy '{strategy}'")
    df[c] = df[c].fillna(val)
    return df, f"filled {miss:,} missing values with {strategy} ({jsonable(val)})"


def _convert_type(df, step):
    c, to = step["column"], step["to"]
    before_null = int(df[c].isna().sum())
    if to == "numeric":
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(r"[,\s$€£%]", "", regex=True)
                              .replace({"nan": None, "None": None, "": None}), errors="coerce")
    elif to == "datetime":
        df[c] = pd.to_datetime(df[c], errors="coerce", format="mixed")
    elif to == "string":
        df[c] = df[c].astype("string")
    elif to == "category":
        df[c] = df[c].astype("category")
    elif to == "integer":
        df[c] = pd.to_numeric(df[c], errors="coerce").round().astype("Int64")
    else:
        raise ValueError(f"Unknown target type '{to}'")
    coerced = int(df[c].isna().sum()) - before_null
    return df, f"converted to {to}" + (f"; {coerced:,} unparseable values set to null" if coerced > 0 else "")


def _trim(df, step):
    c = step["column"]
    df[c] = df[c].map(lambda v: v.strip() if isinstance(v, str) else v)
    return df, "trimmed whitespace"


def _case(df, step):
    c, case = step["column"], step.get("case", "title")
    df[c] = df[c].map(lambda v: getattr(v.strip(), case)() if isinstance(v, str) else v)
    return df, f"standardized to {case} case ({df[c].nunique()} distinct values remain)"


def _map_values(df, step):
    c, mapping = step["column"], step.get("mapping", {})
    n = int(df[c].isin(mapping.keys()).sum())
    df[c] = df[c].replace(mapping)
    return df, f"remapped {n:,} values"


def _invalid_to_null(df, step):
    c, rule = step["column"], step.get("rule", "negative")
    s = pd.to_numeric(df[c], errors="coerce")
    if rule == "negative":
        mask = s < 0
    elif rule == "range":
        lo, hi = step.get("min", -np.inf), step.get("max", np.inf)
        mask = (s < lo) | (s > hi)
    else:
        raise ValueError(f"Unknown rule '{rule}'")
    df.loc[mask, c] = np.nan
    return df, f"set {int(mask.sum()):,} invalid values to null"


def _outliers(df, step):
    c, method, action = step["column"], step.get("method", "iqr"), step.get("action", "clip")
    s = pd.to_numeric(df[c], errors="coerce")
    if method == "iqr":
        k = float(step.get("k", 1.5))
        q1, q3 = s.quantile([0.25, 0.75])
        lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    else:
        z = float(step.get("z", 3))
        lo, hi = s.mean() - z * s.std(), s.mean() + z * s.std()
    mask = (s < lo) | (s > hi)
    n = int(mask.sum())
    if action == "clip":
        df[c] = s.clip(lo, hi)
    elif action == "remove":
        df = df[~mask.fillna(False)].reset_index(drop=True)
    elif action == "flag":
        df[f"{c}_is_outlier"] = mask.astype(int)
    else:
        raise ValueError(f"Unknown outlier action '{action}'")
    return df, f"{action} {n:,} outliers outside [{fmt(lo)}, {fmt(hi)}]"


def _normalize(df, step):
    c, method = step["column"], step.get("method", "zscore")
    s = pd.to_numeric(df[c], errors="coerce")
    name = step.get("new_column") or c
    if method == "zscore":
        df[name] = (s - s.mean()) / (s.std() or 1)
    elif method == "minmax":
        rng = (s.max() - s.min()) or 1
        df[name] = (s - s.min()) / rng
    elif method == "log":
        if (s < 0).any():
            raise ValueError("log transform requires non-negative values")
        df[name] = np.log1p(s)
    else:
        raise ValueError(f"Unknown normalization '{method}'")
    return df, f"{method} transform → {name}"


def _encode(df, step):
    c, method = step["column"], step.get("method", "onehot")
    if method == "onehot":
        dummies = pd.get_dummies(df[c], prefix=c, dummy_na=False, dtype=int)
        df = pd.concat([df.drop(columns=[c]), dummies], axis=1)
        return df, f"one-hot encoded into {dummies.shape[1]} columns"
    if method == "label":
        codes, uniques = pd.factorize(df[c])
        df[f"{c}_code"] = np.where(codes < 0, np.nan, codes)
        return df, f"label encoded {len(uniques)} categories → {c}_code"
    raise ValueError(f"Unknown encoding '{method}'")


def _datetime_parts(df, step):
    c = step["column"]
    s = pd.to_datetime(df[c], errors="coerce")
    for part in ("year", "month", "day", "dayofweek", "quarter"):
        df[f"{c}_{part}"] = getattr(s.dt, part)
    return df, "extracted year, month, day, dayofweek, quarter"


def _ratio(df, step):
    a, b = step["numerator"], step["denominator"]
    name = step.get("new_column") or f"{a}_per_{b}"
    den = pd.to_numeric(df[b], errors="coerce").replace(0, np.nan)
    df[name] = pd.to_numeric(df[a], errors="coerce") / den
    return df, f"created {name}"


def _bin(df, step):
    c, bins = step["column"], int(step.get("bins", 5))
    df[f"{c}_bin"] = pd.qcut(pd.to_numeric(df[c], errors="coerce"), q=bins, duplicates="drop").astype(str)
    return df, f"binned into {bins} quantile groups"


def _filter_rows(df, step):
    n = len(df)
    df = df.query(step["expression"], engine="python").reset_index(drop=True)
    return df, f"kept {len(df):,} of {n:,} rows"


def _rename(df, step):
    return df.rename(columns={step["column"]: step["new_name"]}), f"renamed to {step['new_name']}"


OPS = {
    "drop_duplicates": _drop_duplicates, "drop_column": _drop_column, "impute": _impute,
    "convert_type": _convert_type, "trim_whitespace": _trim, "standardize_case": _case,
    "map_values": _map_values, "invalid_to_null": _invalid_to_null, "handle_outliers": _outliers,
    "normalize": _normalize, "encode": _encode, "datetime_parts": _datetime_parts, "ratio": _ratio,
    "bin": _bin, "filter_rows": _filter_rows, "rename": _rename,
}


def compare(before: dict, after: dict) -> dict:
    """Before/after quality summary."""
    def counts(rep):
        out: dict[str, int] = {}
        for i in rep["issues"]:
            out[i["type"]] = out.get(i["type"], 0) + 1
        return out
    return {
        "score_before": before["score"], "score_after": after["score"],
        "rows_before": before["n_rows"], "rows_after": after["n_rows"],
        "cols_before": before["n_cols"], "cols_after": after["n_cols"],
        "missing_before": sum(c["missing"] for c in before["schema"]),
        "missing_after": sum(c["missing"] for c in after["schema"]),
        "issues_before": counts(before), "issues_after": counts(after),
    }


def categorical_summary(df: pd.DataFrame) -> list[str]:
    return categorical_cols(df)
