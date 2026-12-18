"""What-if simulation using trained models. Results are always labelled as simulated."""
import numpy as np
import pandas as pd

from ..utils import fmt, jsonable
from . import automl, charts


def _apply(df: pd.DataFrame, changes: list[dict]) -> pd.DataFrame:
    out = df.copy()
    for ch in changes:
        c, op, v = ch["feature"], ch.get("op", "pct"), ch.get("value")
        if c not in out:
            raise ValueError(f"Feature '{c}' not in data")
        mask = pd.Series(True, index=out.index)
        if ch.get("where_column"):
            mask = out[ch["where_column"]].astype(str) == str(ch.get("where_value"))
        if op == "set":
            out.loc[mask, c] = v
            continue
        s = pd.to_numeric(out[c], errors="coerce")
        if op == "pct":
            out.loc[mask, c] = s[mask] * (1 + float(v) / 100)
        elif op == "add":
            out.loc[mask, c] = s[mask] + float(v)
        elif op == "multiply":
            out.loc[mask, c] = s[mask] * float(v)
        else:
            raise ValueError(f"Unknown op '{op}'")
    return out


def _aggregate(bundle, pred: pd.DataFrame) -> dict:
    if bundle["task"] == "classification":
        classes = bundle["classes"]
        pos = classes[-1]
        col = f"p_{pos}"
        rate = float(pred[col].mean()) if col in pred else float((pred["prediction"] == pos).mean())
        return {"metric": f"Mean P({bundle['target']} = {pos})", "value": rate,
                "expected_count": rate * len(pred)}
    return {"metric": f"Total predicted {bundle['target']}", "value": float(pred["prediction"].sum()),
            "mean": float(pred["prediction"].mean())}


def _extrapolation(bundle_baseline: dict, df: pd.DataFrame, changes: list[dict]) -> list[str]:
    warns = []
    for ch in changes:
        b = bundle_baseline.get(ch["feature"])
        if b and b.get("type") == "numeric" and pd.api.types.is_numeric_dtype(df[ch["feature"]]):
            lo, hi = b["edges"][0], b["edges"][-1]
            s = pd.to_numeric(df[ch["feature"]], errors="coerce")
            frac = float(((s < lo) | (s > hi)).mean())
            if frac > 0.05:
                warns.append(f"{100 * frac:.0f}% of scenario values for {ch['feature']} fall outside the training "
                             f"range [{fmt(lo)}, {fmt(hi)}]; the model is extrapolating and results are less reliable.")
    return warns


def simulate(bundle: dict, baseline_stats: dict, df: pd.DataFrame, scenarios: list[dict]) -> dict:
    if bundle["task"] == "clustering":
        raise ValueError("What-if simulation requires a classification or regression model")
    base_pred = automl.predict(bundle, df)
    base = _aggregate(bundle, base_pred)
    results = []
    for sc in scenarios:
        mod = _apply(df, sc["changes"])
        pred = automl.predict(bundle, mod)
        agg = _aggregate(bundle, pred)
        delta = agg["value"] - base["value"]
        row_delta = (pred[f"p_{bundle['classes'][-1]}"] - base_pred[f"p_{bundle['classes'][-1]}"]
                     if bundle["task"] == "classification" and f"p_{bundle['classes'][-1]}" in pred
                     else pred["prediction"] - base_pred["prediction"] if bundle["task"] == "regression" else None)
        results.append({
            "name": sc.get("name") or ", ".join(f"{c['feature']} {c.get('op', 'pct')} {c.get('value')}"
                                                for c in sc["changes"]),
            "changes": sc["changes"], **agg, "delta": delta,
            "pct_delta": delta / abs(base["value"]) if base["value"] else None,
            "rows_affected": int((row_delta.abs() > 1e-12).sum()) if row_delta is not None else None,
            "row_delta_quantiles": row_delta.quantile([0.05, 0.5, 0.95]).tolist() if row_delta is not None else None,
            "warnings": _extrapolation(baseline_stats, mod, sc["changes"]),
        })
    names = ["Baseline (observed inputs)"] + [r["name"] for r in results]
    vals = [base["value"]] + [r["value"] for r in results]
    chart = charts.bar(names, vals, "", "", base["metric"],
                       colors=[charts.PALETTE[2]] + [charts.TEAL] * len(results))
    lines = [f"{r['name']}: {base['metric'].lower()} {fmt(base['value'])} → {fmt(r['value'])} "
             f"({100 * r['pct_delta']:+.1f}%)" if r["pct_delta"] is not None else r["name"] for r in results]
    return jsonable({
        "simulated": True, "baseline": base, "scenarios": results, "chart": chart, "n_rows": len(df),
        "summary": "SIMULATED — " + "; ".join(lines) + ".",
        "assumptions": [
            "Only the specified inputs change; all other variables keep their observed values.",
            "The model captures associations learned from historical data, not causal effects. If the changed "
            "variable is correlated with unmodelled factors, real outcomes may differ.",
            "Relationships are assumed to remain stable under the scenario (no structural change).",
        ],
    })


def sensitivity(bundle: dict, df: pd.DataFrame, feature: str, low: float = -30, high: float = 30, steps: int = 13
                ) -> dict:
    pcts = np.linspace(low, high, steps)
    vals = []
    for p in pcts:
        pred = automl.predict(bundle, _apply(df, [{"feature": feature, "op": "pct", "value": p}]))
        vals.append(_aggregate(bundle, pred)["value"])
    metric = _aggregate(bundle, automl.predict(bundle, df))["metric"]
    return jsonable({"simulated": True, "feature": feature, "pct_changes": pcts.tolist(), "values": vals,
                     "metric": metric,
                     "chart": charts.line([f"{p:+.0f}%" for p in pcts], {metric: vals}, "",
                                          f"Change in {feature}", metric),
                     "summary": f"SIMULATED sensitivity of {metric.lower()} to {feature} from {low:+.0f}% to "
                                f"{high:+.0f}%: ranges {fmt(min(vals))} to {fmt(max(vals))}."})
