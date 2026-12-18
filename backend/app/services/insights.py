"""Automated insights and root-cause analysis.

Every insight carries an `evidence` block with the exact numbers it is based on, and
recommendations reference the insight ids that justify them.
"""
import numpy as np
import pandas as pd
from scipy import stats

from ..utils import categorical_cols, datetime_cols, fmt, jsonable, numeric_cols
from . import charts
from .ingestion import semantic_type

# Ordered by how likely the word denotes the headline business metric.
_METRIC_PRIORITY = ["revenue", "sales", "profit", "gmv", "income", "amount", "total", "value", "orders", "units",
                    "qty", "quantity", "price", "charges", "spend", "cost"]


def pick_metric(df: pd.DataFrame) -> str | None:
    num = [c for c in numeric_cols(df) if semantic_type(df[c]) == "numeric"]
    def rank(c):
        n = c.lower()
        return next((i for i, w in enumerate(_METRIC_PRIORITY) if w in n), len(_METRIC_PRIORITY))
    ranked = sorted(num, key=rank)
    return ranked[0] if ranked else None


def pick_dimensions(df: pd.DataFrame, exclude: set[str]) -> list[str]:
    return [c for c in categorical_cols(df, 30) if c not in exclude and 2 <= df[c].nunique() <= 30][:8]


def _period(span_days: int) -> tuple[str, str]:
    if span_days > 730:
        return "QS", "quarter"
    if span_days > 120:
        return "MS", "month"
    if span_days > 28:
        return "W", "week"
    return "D", "day"


def run(df: pd.DataFrame, metric: str | None = None, date_col: str | None = None,
        dimensions: list[str] | None = None) -> dict:
    metric = metric or pick_metric(df)
    if not metric:
        raise ValueError("No numeric metric found to analyse")
    df = df.copy()
    df[metric] = pd.to_numeric(df[metric], errors="coerce")
    dts = datetime_cols(df)
    date_col = date_col or (dts[0] if dts else None)
    dims = dimensions or pick_dimensions(df, {metric, date_col} if date_col else {metric})
    insights: list[dict] = []
    chart_list: list[dict] = []

    def add(kind, severity, title, text, evidence, chart=None):
        iid = f"I{len(insights) + 1}"
        insights.append({"id": iid, "type": kind, "severity": severity, "title": title, "explanation": text,
                         "evidence": evidence})
        if chart:
            chart_list.append({"id": iid, "title": title, "figure": chart})
        return iid

    change_id = None
    rca = []
    # ---------------------------------------------------------- change over time + root cause
    if date_col:
        d = df.dropna(subset=[date_col, metric])
        span = (d[date_col].max() - d[date_col].min()).days
        freq, pname = _period(span)
        series = d.set_index(date_col)[metric].resample(freq).sum()
        # Drop a trailing incomplete period (fewer days of data than a typical period).
        last_start = series.index[-1] if len(series) else None
        if len(series) >= 3 and last_start is not None:
            last_days = (d[date_col].max() - last_start).days + 1
            typical = {"D": 1, "W": 7, "MS": 28, "QS": 85}[freq]
            if last_days < 0.6 * typical:
                series = series.iloc[:-1]
        if len(series) >= 3:
            cur, prev = series.iloc[-1], series.iloc[-2]
            pct = (cur - prev) / abs(prev) if prev else None
            hist = series.pct_change().replace([np.inf, -np.inf], np.nan).dropna().iloc[:-1]
            z = (pct - hist.mean()) / hist.std() if pct is not None and len(hist) >= 3 and hist.std() > 0 else None
            unusual = z is not None and abs(z) > 2
            cur_label, prev_label = series.index[-1].strftime("%Y-%m-%d"), series.index[-2].strftime("%Y-%m-%d")
            change_id = add(
                "change", "high" if unusual else "medium",
                f"{metric} {'rose' if cur >= prev else 'fell'} {fmt(abs(pct) * 100) + '%' if pct is not None else ''} "
                f"in the latest {pname}",
                f"Total {metric} was {fmt(cur)} in the {pname} starting {cur_label} vs {fmt(prev)} in the previous "
                f"{pname}." + (f" This change is unusual compared to typical {pname}-to-{pname} movements "
                               f"(z = {z:.1f})." if unusual else
                               f" This is within the normal range of {pname}-to-{pname} variation"
                               + (f" (z = {z:.1f})." if z is not None else ".")),
                {"current_period": cur_label, "previous_period": prev_label, "current": cur, "previous": prev,
                 "pct_change": pct, "z_score": z, "periods_analyzed": len(series)},
                charts.line(series.index.strftime("%Y-%m-%d").tolist(), {metric: series.values.tolist()}, "",
                            date_col, metric))
            # Root cause: decompose the change by dimension segments.
            cur_mask = (d[date_col] >= series.index[-1]) & (d[date_col] < series.index[-1] + pd.tseries.frequencies.to_offset(freq))
            prev_mask = (d[date_col] >= series.index[-2]) & (d[date_col] < series.index[-1])
            total_delta = cur - prev
            for dim in dims:
                a = d[prev_mask].groupby(dim, observed=True)[metric].sum()
                b = d[cur_mask].groupby(dim, observed=True)[metric].sum()
                seg = pd.concat([a.rename("previous"), b.rename("current")], axis=1).fillna(0)
                seg["delta"] = seg["current"] - seg["previous"]
                # Share of the *gross* movement (sum of absolute segment changes) is always within
                # [-100%, 100%], even when segments offset each other and the net change is tiny.
                gross = seg["delta"].abs().sum()
                seg["share_of_change"] = seg["delta"] / gross if gross else 0.0
                seg = seg.sort_values("delta", key=np.abs, ascending=False)
                if len(seg) and gross:
                    rca.append({"dimension": dim, "segments": seg.head(8).reset_index().rename(
                        columns={dim: "segment"}).to_dict(orient="records"),
                                "top_share": float(seg["share_of_change"].iloc[0])})
            rca.sort(key=lambda r: -abs(r["top_share"]))
            # Only attribute a root cause when the overall change is material.
            material = pct is not None and (abs(pct) >= 0.05 or (z is not None and abs(z) > 2))
            for r in (rca[:2] if material else []):
                top = r["segments"][0]
                if abs(r["top_share"]) >= 0.3:
                    add("root_cause", "high",
                        f"{r['dimension']} = '{top['segment']}' accounts for {100 * abs(r['top_share']):.0f}% of the "
                        f"movement",
                        f"{metric} for '{top['segment']}' moved from {fmt(top['previous'])} to {fmt(top['current'])} "
                        f"({'+' if top['delta'] >= 0 else ''}{fmt(top['delta'])}); the net change across all segments "
                        f"was {fmt(total_delta)}. Share is measured against the sum of absolute segment changes. "
                        f"This identifies where the change happened, not why; investigate operational events "
                        f"affecting this segment.",
                        {"dimension": r["dimension"], "segment": top, "total_change": total_delta},
                        charts.bar([str(s["segment"]) for s in r["segments"]], [s["delta"] for s in r["segments"]],
                                   "", r["dimension"], f"Δ {metric}",
                                   colors=[charts.NAVY if s["delta"] >= 0 else "#c08457" for s in r["segments"]]))
            # Anomalous periods
            if len(series) >= 8:
                roll = series.rolling(6, min_periods=4)
                zs = ((series - roll.mean().shift(1)) / roll.std().shift(1)).dropna()
                outl = zs[abs(zs) > 2.5]
                if len(outl):
                    add("anomaly", "medium", f"{len(outl)} unusual {pname}(s) in {metric}",
                        "Periods deviating > 2.5 standard deviations from the trailing 6-period average: "
                        + ", ".join(f"{i.strftime('%Y-%m-%d')} ({'+' if v > 0 else ''}{v:.1f}σ)" for i, v in outl.items())
                        + ".", {"periods": {i.strftime("%Y-%m-%d"): float(v) for i, v in outl.items()}})

    # ---------------------------------------------------------- segment performance
    for dim in dims[:5]:
        g = df.groupby(dim, observed=True)[metric]
        summary = g.agg(["count", "sum", "mean"]).sort_values("sum", ascending=False)
        if len(summary) < 2:
            continue
        share = summary["sum"] / summary["sum"].sum() if summary["sum"].sum() else summary["sum"] * 0
        top = summary.index[0]
        a = df.loc[df[dim] == top, metric].dropna()
        b = df.loc[df[dim] != top, metric].dropna()
        p = stats.mannwhitneyu(a, b).pvalue if len(a) >= 5 and len(b) >= 5 else None
        k = (share.cumsum() <= 0.8).sum() + 1
        add("segment", "medium" if share.iloc[0] > 0.3 else "low",
            f"'{top}' leads {dim} with {100 * share.iloc[0]:.0f}% of total {metric}",
            f"Top {k} of {len(summary)} {dim} values make up 80% of total {metric}. Average {metric} per record for "
            f"'{top}' is {fmt(summary['mean'].iloc[0])} vs {fmt(b.mean())} for the rest"
            + (f" (Mann–Whitney p {'< 0.001' if p < 0.001 else f'= {p:.3f}'})." if p is not None else "."),
            {"dimension": dim, "table": summary.head(10).reset_index().to_dict(orient="records"),
             "pareto_k": int(k), "p_value": p},
            charts.bar(summary.index[:15].tolist(), summary["sum"].iloc[:15].tolist(), "", dim, f"Total {metric}"))

    # ---------------------------------------------------------- drivers
    others = [c for c in numeric_cols(df) if c != metric and semantic_type(df[c]) == "numeric"]
    drivers = []
    for c in others[:25]:
        x = df[[c, metric]].dropna()
        if len(x) < 20 or x[c].std() == 0 or x[metric].std() == 0:
            continue
        rho, p = stats.spearmanr(x[c], x[metric])
        if p < 0.01 and abs(rho) >= 0.3:
            drivers.append({"variable": c, "spearman": float(rho), "p_value": float(p), "n": len(x)})
    drivers.sort(key=lambda d: -abs(d["spearman"]))
    for dr in drivers[:3]:
        caveat = ""
        if date_col:
            # Check whether a shared time trend could explain the association (possible confounding).
            t = df[[date_col, dr["variable"], metric]].dropna()
            t = t.assign(_t=t[date_col].astype("int64") // 10**9)
            r_xt = stats.spearmanr(t["_t"], t[dr["variable"]])[0]
            r_yt = stats.spearmanr(t["_t"], t[metric])[0]
            if abs(r_xt) > 0.5 and abs(r_yt) > 0.5:
                caveat = (f" Both variables trend strongly over time (ρ with time: {r_xt:.2f} and {r_yt:.2f}), so the "
                          f"association may be driven by a shared trend rather than a direct effect.")
        add("driver", "medium" if abs(dr["spearman"]) >= 0.5 else "low",
            f"{dr['variable']} is {'positively' if dr['spearman'] > 0 else 'negatively'} associated with {metric}",
            f"Spearman ρ = {dr['spearman']:.2f} (p < 0.01, n = {dr['n']:,}). This is a correlation; it suggests "
            f"{dr['variable']} is worth investigating as a lever, but an experiment or causal model is needed to "
            f"confirm an effect." + caveat, dr,
            charts.scatter(df, dr["variable"], metric, title=""))

    # ---------------------------------------------------------- data caveats
    miss = df[metric].isna().mean()
    if miss > 0.05:
        add("data_quality", "medium", f"{100 * miss:.0f}% of {metric} values are missing",
            "Totals and averages above exclude missing values and may be biased if missingness is not random.",
            {"missing_fraction": miss})

    recs = _recommendations(insights, metric)
    return jsonable({"metric": metric, "date_column": date_col, "dimensions": dims, "insights": insights,
                     "root_cause": rca[:4], "drivers": drivers[:10], "recommendations": recs, "charts": chart_list,
                     "caveat": "Insights are derived from observational data. Associations identify where to look; "
                               "they do not prove causation."})


def _recommendations(insights: list[dict], metric: str) -> list[dict]:
    recs = []
    for i in insights:
        ev = i["evidence"]
        if i["type"] == "root_cause":
            seg = ev["segment"]
            direction = "decline" if seg["delta"] < 0 else "growth"
            recs.append({"text": f"Investigate the {direction} in {ev['dimension']} '{seg['segment']}' first — it "
                                 f"explains most of the overall change in {metric}. Review pricing, supply, campaign "
                                 f"or operational changes for this segment in the period.",
                         "evidence": [i["id"]], "priority": "high"})
        elif i["type"] == "change" and ev.get("z_score") is not None and abs(ev["z_score"]) > 2:
            recs.append({"text": f"Treat the latest movement in {metric} as an anomaly: confirm data completeness for "
                                 f"the period before acting, then drill into segments.",
                         "evidence": [i["id"]], "priority": "high"})
        elif i["type"] == "driver" and abs(ev["spearman"]) >= 0.4:
            recs.append({"text": f"Run a controlled test (A/B or staged rollout) varying {ev['variable']} to measure "
                                 f"its causal effect on {metric} before reallocating budget.",
                         "evidence": [i["id"]], "priority": "medium"})
        elif i["type"] == "segment" and ev.get("pareto_k", 99) <= 3:
            recs.append({"text": f"{metric} is concentrated in a few {ev['dimension']} values; protect these "
                                 f"segments (retention, availability) and assess dependency risk.",
                         "evidence": [i["id"]], "priority": "medium"})
        elif i["type"] == "anomaly":
            recs.append({"text": "Annotate the unusual periods with known events (holidays, outages, promotions) "
                                 "so forecasts and comparisons can account for them.",
                         "evidence": [i["id"]], "priority": "low"})
        elif i["type"] == "data_quality":
            recs.append({"text": f"Improve capture of {metric}: missing values limit the reliability of totals.",
                         "evidence": [i["id"]], "priority": "medium"})
    return recs
