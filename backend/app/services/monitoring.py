"""Data quality, data drift, prediction drift and concept-drift (performance) monitoring."""
import numpy as np
import pandas as pd
from scipy import stats

from ..utils import fmt, jsonable
from . import automl, charts, cleaning


def _psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(expected, 1e-6, None)
    a = np.clip(actual, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def _status(psi: float) -> str:
    return "alert" if psi >= 0.25 else "warning" if psi >= 0.1 else "ok"


def feature_drift(baseline: dict, df: pd.DataFrame) -> list[dict]:
    out = []
    for c, b in baseline.items():
        if c not in df:
            out.append({"feature": c, "status": "alert", "psi": None, "detail": "column missing in new data"})
            continue
        s = df[c]
        miss_new = float(s.isna().mean())
        if b["type"] == "numeric":
            v = pd.to_numeric(s, errors="coerce").dropna()
            if v.empty:
                continue
            edges = np.array(b["edges"], dtype=float)
            if len(edges) < 3:
                continue
            inner = edges[1:-1]
            ref = np.array(b["sample"], dtype=float)
            e = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=len(edges) - 1) / len(ref)
            a = np.bincount(np.searchsorted(inner, v.values, side="right"), minlength=len(edges) - 1) / len(v)
            psi = _psi(e, a)
            ks = stats.ks_2samp(ref, v.sample(min(len(v), 5000), random_state=0).values)
            out.append({"feature": c, "type": "numeric", "psi": psi, "ks_stat": float(ks.statistic),
                        "ks_p": float(ks.pvalue), "baseline_mean": b["mean"], "current_mean": float(v.mean()),
                        "mean_shift_sd": (float(v.mean()) - b["mean"]) / (b["std"] or 1),
                        "missing_baseline": b["missing"], "missing_current": miss_new, "status": _status(psi)})
        else:
            cur = s.astype(str).value_counts(normalize=True)
            cats = set(b["freq"]) | set(cur.index[:30])
            e = np.array([b["freq"].get(k, 0) for k in cats])
            a = np.array([cur.get(k, 0) for k in cats])
            psi = _psi(e, a)
            unseen = [k for k in cur.index[:30] if k not in b["freq"]]
            out.append({"feature": c, "type": "categorical", "psi": psi, "unseen_categories": unseen[:10],
                        "missing_baseline": b["missing"], "missing_current": miss_new, "status": _status(psi)})
    return sorted(out, key=lambda r: -(r["psi"] or 99))


def check_model(model_row, bundle: dict, df: pd.DataFrame) -> dict:
    drift = feature_drift(model_row.details.get("baseline", {}), df)
    n_alert = sum(d["status"] == "alert" for d in drift)
    n_warn = sum(d["status"] == "warning" for d in drift)
    # prediction drift
    pred = automl.predict(bundle, df)
    pcol = "prediction" if "prediction" in pred else "cluster"
    base_pd = model_row.details.get("train_prediction_dist", {})
    pred_drift = None
    if base_pd.get("type") == "categorical":
        cur = pred[pcol].astype(str).value_counts(normalize=True)
        cats = set(base_pd["freq"]) | set(cur.index)
        pred_drift = _psi(np.array([base_pd["freq"].get(k, 0) for k in cats]), np.array([cur.get(k, 0) for k in cats]))
    elif base_pd.get("type") == "numeric":
        m, s = base_pd["mean"], base_pd["std"] or 1
        pred_drift = abs(float(pred[pcol].mean()) - m) / s
    # performance (concept drift) if labels available
    perf = None
    target = bundle.get("target")
    if target and target in df and df[target].notna().sum() >= 20:
        d = df[df[target].notna()]
        p = automl.predict(bundle, d)
        if bundle["task"] == "classification":
            from sklearn.metrics import accuracy_score, f1_score
            y = d[target].astype(str).values
            cur = {"accuracy": accuracy_score(y, p["prediction"].astype(str)),
                   "f1": f1_score(y, p["prediction"].astype(str), average="weighted")}
            ref = model_row.metrics.get("accuracy")
            drop = (ref - cur["accuracy"]) / ref if ref else None
            key = "accuracy"
        else:
            from sklearn.metrics import mean_absolute_error, r2_score
            y = pd.to_numeric(d[target], errors="coerce").values
            cur = {"r2": r2_score(y, p["prediction"]), "mae": mean_absolute_error(y, p["prediction"])}
            ref = model_row.metrics.get("mae")
            drop = (cur["mae"] - ref) / ref if ref else None
            key = "mae"
        perf = {"current": cur, "reference": {key: ref}, "degradation": drop,
                "status": "alert" if drop is not None and drop > 0.15 else "warning" if drop is not None and drop > 0.05
                else "ok"}
    status = "alert" if n_alert or (perf and perf["status"] == "alert") else \
        "warning" if n_warn or (perf and perf["status"] == "warning") else "ok"
    retrain = status == "alert" or (perf is not None and perf["status"] != "ok")
    parts = [f"{n_alert} feature(s) with significant drift (PSI ≥ 0.25), {n_warn} with moderate drift"]
    if perf:
        k = list(perf["reference"])[0]
        parts.append(f"{k} changed from {fmt(perf['reference'][k])} to {fmt(perf['current'][k])}"
                     + (f" ({100 * perf['degradation']:+.1f}% worse)" if perf["degradation"] is not None else ""))
    if pred_drift is not None:
        parts.append(f"prediction drift {'PSI' if base_pd.get('type') == 'categorical' else 'shift (SD)'} "
                     f"{pred_drift:.2f}")
    summary = "; ".join(parts) + "." + (" Retraining is recommended." if retrain else "")
    top = [d for d in drift if d["psi"] is not None][:12]
    chart = charts.bar([d["feature"] for d in top], [d["psi"] for d in top], "", "", "PSI", horizontal=True,
                       colors=[{"ok": charts.PALETTE[2], "warning": "#c08457", "alert": "#b45309"}[d["status"]]
                               for d in top])
    return jsonable({"status": status, "summary": summary, "feature_drift": drift, "prediction_drift": pred_drift,
                     "performance": perf, "retrain_recommended": retrain, "chart": chart, "n_rows": len(df)})


def check_quality(df: pd.DataFrame, previous: pd.DataFrame | None = None) -> dict:
    rep = cleaning.assess(df)
    out = {"score": rep["score"], "issues": rep["issues"], "n_rows": len(df)}
    status = "ok" if rep["score"] >= 85 else "warning" if rep["score"] >= 70 else "alert"
    msgs = [f"Quality score {rep['score']}"]
    if previous is not None:
        prev = cleaning.assess(previous)
        out["previous_score"] = prev["score"]
        delta = rep["score"] - prev["score"]
        msgs.append(f"{'+' if delta >= 0 else ''}{delta:.1f} vs previous version")
        if delta < -5:
            status = "alert" if delta < -10 else "warning"
        prev_cols, cur_cols = set(previous.columns), set(df.columns)
        if prev_cols != cur_cols:
            out["schema_changes"] = {"added": sorted(cur_cols - prev_cols), "removed": sorted(prev_cols - cur_cols)}
            msgs.append("schema changed")
            status = "warning" if status == "ok" else status
    out["status"] = status
    out["summary"] = "; ".join(msgs) + "."
    return jsonable(out)
