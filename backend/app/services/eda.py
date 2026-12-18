"""Automated exploratory data analysis: statistics, charts and written findings."""
import numpy as np
import pandas as pd
from scipy import stats

from ..utils import categorical_cols, datetime_cols, fmt, jsonable, numeric_cols
from . import charts
from .ingestion import semantic_type


def describe_numeric(df: pd.DataFrame, cols: list[str]) -> list[dict]:
    out = []
    for c in cols:
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if s.empty:
            continue
        mode = s.mode()
        q = s.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
        out.append({
            "column": c, "count": len(s), "missing": int(df[c].isna().sum()),
            "mean": s.mean(), "median": s.median(), "mode": mode.iloc[0] if len(mode) else None,
            "std": s.std(), "variance": s.var(), "min": s.min(), "max": s.max(),
            "q1": q[0.25], "q3": q[0.75], "iqr": q[0.75] - q[0.25],
            "p01": q[0.01], "p05": q[0.05], "p95": q[0.95], "p99": q[0.99],
            "skewness": s.skew(), "kurtosis": s.kurt(), "sum": s.sum(),
            "cv": s.std() / s.mean() if s.mean() else None,
        })
    return out


def describe_categorical(df: pd.DataFrame, cols: list[str], top: int = 10) -> list[dict]:
    out = []
    for c in cols:
        vc = df[c].value_counts(dropna=False)
        n = len(df)
        out.append({
            "column": c, "unique": int(df[c].nunique(dropna=True)), "missing": int(df[c].isna().sum()),
            "mode": jsonable(vc.index[0]) if len(vc) else None,
            "frequencies": [{"value": jsonable(k), "count": int(v), "pct": round(100 * v / n, 2)}
                            for k, v in vc.head(top).items()],
            "entropy": float(stats.entropy(vc.values)) if len(vc) else 0.0,
        })
    return out


def correlations(df: pd.DataFrame, cols: list[str], method: str = "pearson") -> pd.DataFrame:
    return df[cols].apply(pd.to_numeric, errors="coerce").corr(method=method)


def significant_pairs(df: pd.DataFrame, cols: list[str], threshold: float = 0.3) -> list[dict]:
    pairs = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            d = df[[a, b]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(d) < 10 or d[a].std() == 0 or d[b].std() == 0:
                continue
            r, p = stats.pearsonr(d[a], d[b])
            rho, _ = stats.spearmanr(d[a], d[b])
            if abs(r) >= threshold or abs(rho) >= threshold:
                pairs.append({"a": a, "b": b, "pearson": r, "spearman": rho, "p_value": p, "n": len(d)})
    return sorted(pairs, key=lambda x: -max(abs(x["pearson"]), abs(x["spearman"])))


def _strength(r: float) -> str:
    r = abs(r)
    return "very strong" if r >= 0.8 else "strong" if r >= 0.6 else "moderate" if r >= 0.4 else "weak"


def run(df: pd.DataFrame, max_charts: int = 8) -> dict:
    num = [c for c in numeric_cols(df) if semantic_type(df[c]) not in ("identifier",)]
    cat = [c for c in categorical_cols(df) if df[c].nunique() > 1]
    dts = datetime_cols(df)
    findings: list[dict] = []
    chart_list: list[dict] = []

    num_stats = describe_numeric(df, num)
    cat_stats = describe_categorical(df, cat)

    # ---- distributions
    for st in num_stats:
        sk, ku = st["skewness"], st["kurtosis"]
        if pd.notna(sk) and abs(sk) > 1:
            findings.append(_finding(
                "distribution", "medium",
                f"{st['column']} is {'right' if sk > 0 else 'left'}-skewed (skewness {sk:.2f})",
                f"The mean ({fmt(st['mean'])}) is {'above' if sk > 0 else 'below'} the median ({fmt(st['median'])}), "
                f"so a few {'large' if sk > 0 else 'small'} values pull the average. Prefer the median for typical "
                f"values and consider a log transform before linear modelling.", [st["column"]]))
        if pd.notna(ku) and ku > 3:
            findings.append(_finding(
                "distribution", "low", f"{st['column']} has heavy tails (excess kurtosis {ku:.1f})",
                "Extreme values occur more often than under a normal distribution; tests that assume normality "
                "may be unreliable for this variable.", [st["column"]]))
        if st["iqr"] and st["iqr"] > 0:
            s = pd.to_numeric(df[st["column"]], errors="coerce")
            lo, hi = st["q1"] - 1.5 * st["iqr"], st["q3"] + 1.5 * st["iqr"]
            n_out = int(((s < lo) | (s > hi)).sum())
            st["outliers"] = n_out
            if n_out / max(st["count"], 1) > 0.05:
                findings.append(_finding(
                    "anomaly", "medium", f"{n_out:,} outliers in {st['column']} ({100 * n_out / st['count']:.1f}%)",
                    f"Values outside [{fmt(lo)}, {fmt(hi)}] (1.5×IQR rule). Check whether these are data errors or "
                    f"genuine extreme cases before modelling.", [st["column"]]))

    for cs in cat_stats:
        top = cs["frequencies"][0] if cs["frequencies"] else None
        if top and top["pct"] > 60 and cs["unique"] > 1:
            findings.append(_finding(
                "imbalance", "low", f"{cs['column']} is dominated by '{top['value']}' ({top['pct']:.0f}%)",
                "Strong class imbalance: comparisons involving minority categories rest on few observations, "
                "and classifiers predicting this column need stratification or class weighting.", [cs["column"]]))

    # ---- correlations
    corr = correlations(df, num) if len(num) >= 2 else None
    pairs = significant_pairs(df, num) if len(num) >= 2 else []
    for p in pairs[:8]:
        r = p["pearson"]
        if abs(r) > 0.98:
            findings.append(_finding(
                "redundancy", "medium", f"{p['a']} and {p['b']} are almost identical (r = {r:.3f})",
                "One of them is likely derived from the other. Keep only one in models to avoid multicollinearity.",
                [p["a"], p["b"]]))
            continue
        nonlinear = abs(p["spearman"]) - abs(r) > 0.15
        findings.append(_finding(
            "correlation", "high" if abs(r) >= 0.6 else "medium",
            f"{_strength(max(abs(r), abs(p['spearman']))).capitalize()} {'positive' if r > 0 else 'negative'} "
            f"relationship between {p['a']} and {p['b']}",
            f"Pearson r = {r:.2f}, Spearman ρ = {p['spearman']:.2f} (p {_p(p['p_value'])}, n = {p['n']:,}). "
            + ("The rank correlation is notably stronger, suggesting a monotonic but non-linear relationship. "
               if nonlinear else "")
            + "Correlation does not establish causation; confounders may drive both variables.",
            [p["a"], p["b"]]))

    # ---- group differences (categorical vs numeric)
    group_effects = []
    for g in [c for c in cat if 2 <= df[c].nunique() <= 12][:6]:
        for v in num[:10]:
            d = df[[g, v]].dropna()
            groups = [x[v].values for _, x in d.groupby(g, observed=True) if len(x) >= 5]
            if len(groups) < 2:
                continue
            try:
                h, p = stats.kruskal(*groups)
            except ValueError:
                continue
            n = sum(len(x) for x in groups)
            eps2 = (h - len(groups) + 1) / (n - len(groups)) if n > len(groups) else 0
            if p < 0.01 and eps2 > 0.06:
                means = d.groupby(g, observed=True)[v].median().sort_values(ascending=False)
                group_effects.append({"group": g, "value": v, "p": p, "effect": eps2, "medians": means})
    for ge in sorted(group_effects, key=lambda x: -x["effect"])[:5]:
        m = ge["medians"]
        findings.append(_finding(
            "relationship", "high" if ge["effect"] > 0.14 else "medium",
            f"{ge['value']} differs substantially across {ge['group']}",
            f"Median {ge['value']} ranges from {fmt(m.iloc[-1])} ('{m.index[-1]}') to {fmt(m.iloc[0])} "
            f"('{m.index[0]}'). Kruskal–Wallis p {_p(ge['p'])}, effect size ε² = {ge['effect']:.2f} "
            f"({'large' if ge['effect'] > 0.14 else 'medium'}).", [ge["group"], ge["value"]]))

    # ---- trends over time
    trend_charts = []
    if dts and num:
        tcol = dts[0]
        d = df[[tcol] + num[:6]].dropna(subset=[tcol]).sort_values(tcol)
        span = (d[tcol].max() - d[tcol].min()).days if len(d) else 0
        freq = "D" if span <= 90 else "W" if span <= 730 else "MS"
        agg = d.set_index(tcol)[num[:6]].resample(freq).sum(min_count=1).dropna(how="all")
        if len(agg) >= 4:
            for v in num[:6]:
                s = agg[v].dropna()
                if len(s) < 4:
                    continue
                rho, p = stats.spearmanr(np.arange(len(s)), s.values)
                if p < 0.05 and abs(rho) > 0.4:
                    k = max(1, len(s) // 4)
                    first, last = s.iloc[:k].mean(), s.iloc[-k:].mean()
                    change = (last - first) / abs(first) * 100 if first else None
                    findings.append(_finding(
                        "trend", "high", f"{v} shows a {'rising' if rho > 0 else 'falling'} trend over {tcol}",
                        f"Spearman trend ρ = {rho:.2f} (p {_p(p)}) across {len(s)} periods"
                        + (f"; the latest quarter of periods averages {fmt(abs(change))}% "
                           f"{'higher' if change > 0 else 'lower'} than the first." if change is not None else "."),
                        [tcol, v]))
            trend_charts.append({"id": "trend", "title": f"Totals over time ({ {'D': 'daily', 'W': 'weekly', 'MS': 'monthly'}[freq]})",
                                 "figure": charts.line(agg.index.astype(str).tolist(),
                                                       {c: agg[c].tolist() for c in num[:4]},
                                                       "", tcol, "Total")})

    # ---- multivariate anomalies
    anomaly = None
    if len(num) >= 2 and len(df) >= 50:
        from sklearn.ensemble import IsolationForest
        X = df[num].apply(pd.to_numeric, errors="coerce")
        X = X.fillna(X.median())
        iso = IsolationForest(contamination="auto", random_state=0, n_estimators=150).fit(X)
        scores = -iso.score_samples(X)
        thr = np.quantile(scores, 0.99)
        idx = np.argsort(scores)[::-1][:10]
        anomaly = {"n_flagged": int((scores >= thr).sum()), "top_rows": jsonable(df.iloc[idx].assign(
            anomaly_score=scores[idx]).to_dict(orient="records"))}
        findings.append(_finding(
            "anomaly", "low", f"{anomaly['n_flagged']} rows look unusual across multiple variables",
            "Isolation Forest flags the 1% of rows that are easiest to isolate in the joint distribution of "
            "numeric variables. Review them in the anomaly table for errors or interesting edge cases.", num[:5]))

    # ---- charts
    for st in num_stats[:max_charts]:
        chart_list.append({"id": f"dist-{st['column']}", "group": "distribution", "title": f"Distribution: {st['column']}",
                           "figure": charts.distribution(df[st["column"]])})
    if num:
        chart_list.append({"id": "box", "group": "box", "title": "Box plots (standardized)",
                           "figure": charts.box(_zscore(df, num[:10]), num[:10], "")})
    if corr is not None:
        chart_list.append({"id": "corr", "group": "correlation", "title": "Correlation matrix (Pearson)",
                           "figure": charts.heatmap(corr.round(3), "")})
    for p in pairs[:4]:
        chart_list.append({"id": f"sc-{p['a']}-{p['b']}", "group": "scatter", "title": f"{p['b']} vs {p['a']}",
                           "figure": charts.scatter(df, p["a"], p["b"])})
    for cs in cat_stats[:max_charts]:
        f = cs["frequencies"]
        chart_list.append({"id": f"bar-{cs['column']}", "group": "categorical", "title": f"Frequency: {cs['column']}",
                           "figure": charts.bar([x["value"] for x in f], [x["count"] for x in f], "", cs["column"],
                                                "Count")})
    for ge in sorted(group_effects, key=lambda x: -x["effect"])[:3]:
        chart_list.append({"id": f"bx-{ge['group']}-{ge['value']}", "group": "relationship",
                           "title": f"{ge['value']} by {ge['group']}",
                           "figure": charts.box_by(df, ge["value"], ge["group"])})
    chart_list += trend_charts
    if 3 <= len(num):
        top = _top_variance(df, num, 4)
        chart_list.append({"id": "pair", "group": "pair", "title": "Pair plot", "figure": charts.pair(df, top)})

    sev_rank = {"high": 0, "medium": 1, "low": 2}
    findings.sort(key=lambda f: sev_rank[f["severity"]])
    return jsonable({
        "overview": {"rows": len(df), "columns": df.shape[1], "numeric": len(num), "categorical": len(cat),
                     "datetime": len(dts), "missing_cells": int(df.isna().sum().sum()),
                     "duplicate_rows": int(df.duplicated().sum()),
                     "memory_mb": round(df.memory_usage(deep=True).sum() / 1e6, 2)},
        "numeric": num_stats, "categorical": cat_stats,
        "correlation": {"columns": list(corr.columns), "matrix": corr.round(4).values.tolist()} if corr is not None else None,
        "spearman": ({"columns": num, "matrix": correlations(df, num, "spearman").round(4).values.tolist()}
                     if len(num) >= 2 else None),
        "top_pairs": pairs[:15], "findings": findings, "charts": chart_list, "anomalies": anomaly,
    })


def _zscore(df, cols):
    d = df[cols].apply(pd.to_numeric, errors="coerce")
    return (d - d.mean()) / d.std().replace(0, 1)


def _top_variance(df, cols, k):
    cv = {c: abs(pd.to_numeric(df[c], errors="coerce").std() / (pd.to_numeric(df[c], errors="coerce").mean() or 1))
          for c in cols}
    return sorted(cols, key=lambda c: -(cv[c] if pd.notna(cv[c]) else 0))[:k]


def _finding(kind, severity, title, explanation, columns):
    return {"type": kind, "severity": severity, "title": title, "explanation": explanation, "columns": columns}


def _p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def column_chart(df: pd.DataFrame, chart: str, x: str | None, y: str | None, color: str | None, agg: str = "sum"
                 ) -> dict:
    """On-demand chart builder for the explorer UI."""
    if chart == "histogram":
        return charts.distribution(df[x]) if pd.api.types.is_numeric_dtype(df[x]) else \
            charts.bar(*zip(*df[x].value_counts().head(25).items()), "", x, "Count")
    if chart == "box":
        return charts.box_by(df, y, color) if color else charts.box(df, [x], "")
    if chart == "scatter":
        return charts.scatter(df, x, y, color)
    if chart in ("bar", "line"):
        if y is None:
            vc = df[x].value_counts().head(30)
            return charts.bar(vc.index.tolist(), vc.values.tolist(), "", x, "Count")
        g = df.groupby(x, observed=True)[y].agg(agg)
        if chart == "bar":
            g = g.sort_values(ascending=False).head(30)
            return charts.bar(g.index.tolist(), g.values.tolist(), "", x, f"{agg}({y})")
        g = g.sort_index()
        return charts.line([str(i) for i in g.index], {f"{agg}({y})": g.values.tolist()}, "", x, y)
    if chart == "heatmap":
        num = numeric_cols(df)
        return charts.heatmap(correlations(df, num).round(3), "")
    raise ValueError(f"Unknown chart type '{chart}'")
