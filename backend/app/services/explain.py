"""Explainable AI: SHAP (global + local), LIME (local) and group-fairness checks.

SHAP/LIME operate in the model's transformed feature space (after one-hot encoding etc.);
contributions are then aggregated back to the original input columns so explanations
reference the variables users actually know.
"""
import re

import numpy as np
import pandas as pd

from ..utils import fmt, jsonable
from . import charts

_SENSITIVE = re.compile(r"(gender|sex|race|ethnic|religion|age|nationality|marital|disab)", re.I)


def _split(bundle):
    pipe = bundle["pipeline"]
    return pipe[:-1], pipe[-1]


def _feature_map(pre, features: list[str]) -> tuple[list[str], list[str]]:
    """Return transformed feature names and the original feature each one belongs to."""
    names = list(pre.get_feature_names_out()) if hasattr(pre, "get_feature_names_out") else \
        list(pre[-1].get_feature_names_out())
    # Longest-prefix match handles one-hot ("col_value") and date parts ("col__year").
    ordered = sorted(features, key=len, reverse=True)
    owners = []
    for n in names:
        owner = next((f for f in ordered if n == f or n.startswith(f + "_")), n)
        owners.append(owner)
    return names, owners


def _aggregate(values: np.ndarray, owners: list[str]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for j, o in enumerate(owners):
        out[o] = out.get(o, 0) + values[..., j]
    return out


def _predict_fn(model, task):
    if task == "classification" and hasattr(model, "predict_proba"):
        return model.predict_proba
    return model.predict


def _shap_values(model, Xt: np.ndarray, background: np.ndarray, task: str):
    import shap
    name = type(model).__name__
    try:
        if any(k in name for k in ("Forest", "Tree", "Boost", "XGB")):
            exp = shap.TreeExplainer(model)
            sv = exp(Xt, check_additivity=False)
        elif any(k in name for k in ("Logistic", "Ridge", "Linear", "Lasso")):
            exp = shap.LinearExplainer(model, background)
            sv = exp(Xt)
        else:
            raise TypeError
    except Exception:  # noqa: BLE001 - model-agnostic fallback (permutation SHAP)
        f = _predict_fn(model, task)
        exp = shap.Explainer(f, shap.maskers.Independent(background, max_samples=100), algorithm="permutation")
        sv = exp(Xt, max_evals=max(2 * Xt.shape[1] + 1, 200))
    vals, base = np.asarray(sv.values), np.asarray(sv.base_values)
    return vals, base


def _pick_class(vals, base, class_idx):
    """Reduce multi-output SHAP arrays to a single output (class)."""
    if vals.ndim == 3:
        vals = vals[:, :, class_idx]
        base = base[:, class_idx] if base.ndim == 2 else base
    return vals, base


def global_explanation(bundle: dict, df: pd.DataFrame, n: int = 400, class_index: int | None = None) -> dict:
    if bundle["task"] == "clustering":
        raise ValueError("Use cluster profiles to interpret clustering models")
    pre, model = _split(bundle)
    X = df[bundle["features"]].dropna(how="all")
    X = X.sample(min(len(X), n), random_state=0)
    Xt = np.asarray(pre.transform(X), dtype=float)
    bg = Xt[np.random.default_rng(0).choice(len(Xt), min(100, len(Xt)), replace=False)]
    names, owners = _feature_map(pre, bundle["features"])
    vals, base = _shap_values(model, Xt, bg, bundle["task"])
    classes = bundle.get("classes")
    ci = class_index if class_index is not None else (1 if classes and len(classes) == 2 else 0)
    vals, base = _pick_class(vals, base, ci)
    agg = _aggregate(vals, owners)
    importance = sorted(({"feature": k, "mean_abs_shap": float(np.mean(np.abs(v))),
                          "mean_shap": float(np.mean(v))} for k, v in agg.items()), key=lambda x: -x["mean_abs_shap"])
    # Direction: correlation between feature value and its SHAP value (numeric features only).
    for imp in importance:
        f = imp["feature"]
        if f in X and pd.api.types.is_numeric_dtype(X[f]):
            xv = pd.to_numeric(X[f], errors="coerce").values
            m = ~np.isnan(xv)
            if m.sum() > 5 and np.std(xv[m]) > 0 and np.std(agg[f][m]) > 0:
                imp["direction"] = float(np.corrcoef(xv[m], agg[f][m])[0, 1])
    top = importance[:12]
    beeswarm = _beeswarm(X, agg, [t["feature"] for t in top[:8]])
    target_desc = f"probability of '{classes[ci]}'" if classes else f"predicted {bundle['target']}"
    lines = []
    for t in top[:5]:
        d = t.get("direction")
        trend = "" if d is None or abs(d) < 0.3 else (" — higher values increase the " if d > 0 else
                                                       " — higher values decrease the ") + target_desc
        lines.append(f"{t['feature']} (mean |SHAP| {fmt(t['mean_abs_shap'])}){trend}")
    return jsonable({
        "method": "SHAP", "explained_output": target_desc, "class_index": ci, "n_samples": len(X),
        "base_value": float(np.mean(base)), "importance": importance,
        "summary": "Most influential features on " + target_desc + ": " + "; ".join(lines) + ". SHAP values measure "
                   "each feature's contribution relative to the average prediction; they describe the model, not "
                   "causal effects in the real world.",
        "charts": [
            {"id": "shap-bar", "title": "Global importance (mean |SHAP|)",
             "figure": charts.bar([t["feature"] for t in top], [t["mean_abs_shap"] for t in top], "", "", "mean |SHAP|",
                                  horizontal=True)},
            {"id": "shap-beeswarm", "title": "SHAP value distribution", "figure": beeswarm},
        ],
    })


def _beeswarm(X, agg, feats):
    import plotly.graph_objects as go
    fig = go.Figure()
    for i, f in enumerate(feats[::-1]):
        v = agg[f]
        col = X[f]
        if pd.api.types.is_numeric_dtype(col):
            c = pd.to_numeric(col, errors="coerce")
            norm = ((c - c.min()) / ((c.max() - c.min()) or 1)).fillna(0.5).values
        else:
            norm = np.full(len(v), 0.5)
        jitter = np.random.default_rng(i).uniform(-0.3, 0.3, len(v))
        fig.add_trace(go.Scattergl(x=v, y=np.full(len(v), i) + jitter, mode="markers", showlegend=False,
                                   marker={"size": 5, "color": norm, "colorscale": [[0, "#0f8b8d"], [1, "#b45309"]],
                                           "opacity": 0.7, "showscale": i == 0,
                                           "colorbar": {"title": "Feature value", "tickvals": [0, 1],
                                                        "ticktext": ["low", "high"]}},
                                   hovertemplate=f"{f}: SHAP %{{x:.3f}}<extra></extra>"))
    fig.update_yaxes(tickvals=list(range(len(feats))), ticktext=feats[::-1])
    return charts.to_json(charts._layout(fig, "", "SHAP value (impact on model output)", "",
                                         height=60 + 40 * len(feats)))


def local_explanation(bundle: dict, df: pd.DataFrame, row: dict | int, background_df: pd.DataFrame,
                      method: str = "shap") -> dict:
    pre, model = _split(bundle)
    feats = bundle["features"]
    x = background_df.iloc[[row]][feats] if isinstance(row, int) else pd.DataFrame([row])[feats]
    for c in feats:  # align dtypes with training data
        if c in background_df and pd.api.types.is_numeric_dtype(background_df[c]):
            x[c] = pd.to_numeric(x[c], errors="coerce")
        elif c in background_df and pd.api.types.is_datetime64_any_dtype(background_df[c]):
            x[c] = pd.to_datetime(x[c], errors="coerce")
    bgX = background_df[feats].sample(min(len(background_df), 300), random_state=0)
    bg = np.asarray(pre.transform(bgX), dtype=float)
    xt = np.asarray(pre.transform(x), dtype=float)
    names, owners = _feature_map(pre, feats)
    classes = bundle.get("classes")
    pred_raw = model.predict(xt)[0]
    proba = model.predict_proba(xt)[0].tolist() if hasattr(model, "predict_proba") and classes else None
    ci = int(pred_raw) if classes else 0
    prediction = classes[ci] if classes else float(pred_raw)

    if method == "lime":
        from lime.lime_tabular import LimeTabularExplainer
        exp = LimeTabularExplainer(bg, feature_names=names, mode="classification" if classes else "regression",
                                   discretize_continuous=False, random_state=0)
        f = _predict_fn(model, bundle["task"])
        e = exp.explain_instance(xt[0], f, num_features=min(len(names), 25),
                                 labels=(ci,) if classes else None)
        weights = dict(e.as_map()[ci if classes else 1])
        vec = np.array([weights.get(j, 0.0) for j in range(len(names))])
        agg = {k: float(v) for k, v in _aggregate(vec, owners).items()}
        base = float(e.intercept[ci if classes else 1]) if hasattr(e, "intercept") else None
        local_fit = float(e.score)
    else:
        vals, base_arr = _shap_values(model, xt, bg, bundle["task"])
        vals, base_arr = _pick_class(vals, base_arr, ci)
        agg = {k: float(v[0]) for k, v in _aggregate(vals, owners).items()}
        base = float(np.ravel(base_arr)[0])
        local_fit = None
    contrib = sorted(({"feature": k, "value": jsonable(x.iloc[0][k]) if k in x else None, "contribution": v}
                      for k, v in agg.items()), key=lambda c: -abs(c["contribution"]))
    pos = [c for c in contrib if c["contribution"] > 0][:3]
    neg = [c for c in contrib if c["contribution"] < 0][:3]
    out_name = f"probability of '{prediction}'" if classes else bundle["target"]
    text = (f"Predicted {bundle['target']}: {prediction}"
            + (f" (confidence {100 * max(proba):.1f}%)" if proba else "") + ". "
            + (f"Pushing the {out_name} up: " + ", ".join(f"{c['feature']} = {c['value']}" for c in pos) + ". "
               if pos else "")
            + (f"Pulling it down: " + ", ".join(f"{c['feature']} = {c['value']}" for c in neg) + "." if neg else ""))
    return jsonable({
        "method": method.upper(), "prediction": prediction, "probabilities": dict(zip(classes, proba)) if proba else None,
        "base_value": base, "contributions": contrib, "explanation": text, "local_fit_r2": local_fit,
        "chart": charts.contributions([c["feature"] for c in contrib], [c["contribution"] for c in contrib],
                                      ""),
    })


def bias_report(bundle: dict, df: pd.DataFrame, attribute: str | None = None) -> dict:
    from . import automl
    attrs = [attribute] if attribute else [c for c in df.columns if _SENSITIVE.search(c)]
    attrs = [a for a in attrs if a in df.columns]
    if not attrs:
        return {"attributes": [], "summary": "No sensitive attributes found or specified; choose one to audit."}
    target = bundle["target"]
    d = df[df[target].notna()] if target in df else df
    pred = automl.predict(bundle, d)
    reports = []
    for a in attrs:
        g = d[a]
        if pd.api.types.is_numeric_dtype(g) and g.nunique() > 10:
            g = pd.qcut(g, 4, duplicates="drop").astype(str)
        rows = []
        for level in pd.Series(g).dropna().unique()[:12]:
            m = (g == level).values
            if m.sum() < 10:
                continue
            r = {"group": str(level), "n": int(m.sum())}
            if bundle["task"] == "classification":
                classes = bundle["classes"]
                pos = classes[-1]
                r["positive_rate"] = float((pred["prediction"][m] == pos).mean())
                if target in d:
                    r["accuracy"] = float((pred["prediction"][m].astype(str).values ==
                                           d[target][m].astype(str).values).mean())
            else:
                r["mean_prediction"] = float(pred["prediction"][m].mean())
                if target in d:
                    r["mae"] = float(np.mean(np.abs(pred["prediction"][m].values -
                                                    pd.to_numeric(d[target][m], errors="coerce").values)))
            rows.append(r)
        if not rows:
            continue
        rep = {"attribute": a, "groups": rows}
        if bundle["task"] == "classification":
            rates = [r["positive_rate"] for r in rows]
            di = min(rates) / max(rates) if max(rates) > 0 else None
            rep["disparate_impact"] = di
            rep["flag"] = bool(di is not None and di < 0.8)
            rep["note"] = (f"Disparate impact ratio {di:.2f}" + (" is below the 0.8 four-fifths rule — investigate "
                                                                 "potential bias." if di is not None and di < 0.8 else
                                                                 " is within the four-fifths rule.")) if di else ""
        else:
            means = [r["mean_prediction"] for r in rows]
            spread = (max(means) - min(means)) / (abs(np.mean(means)) or 1)
            rep["relative_spread"] = spread
            rep["flag"] = bool(spread > 0.2)
            rep["note"] = f"Mean predictions differ by {100 * spread:.0f}% across groups."
        reports.append(rep)
    return jsonable({"attributes": reports,
                     "summary": "Group fairness audit. Differences can reflect real-world base rates or model bias; "
                                "domain review is required before drawing conclusions."})
