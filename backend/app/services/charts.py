"""Plotly figure builders. Figures are returned as JSON dicts and rendered by the frontend."""
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

NAVY = "#1e3a5f"
TEAL = "#0f8b8d"
PALETTE = [NAVY, TEAL, "#8a9bb0", "#c08457", "#5b7c99", "#7aa59a", "#a1a1aa", "#8b6f9e"]
MAX_POINTS = 5000


def _layout(fig: go.Figure, title: str = "", x: str = "", y: str = "", height: int = 340) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0, "font": {"size": 14}},
        xaxis_title=x, yaxis_title=y, height=height,
        margin={"l": 50, "r": 20, "t": 40 if title else 16, "b": 45},
        colorway=PALETTE, showlegend=fig.layout.showlegend if fig.layout.showlegend is not None else True,
        template="plotly_white", font={"family": "Inter, system-ui, sans-serif", "size": 12, "color": "#334155"},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(gridcolor="#eef1f5", zeroline=False)
    fig.update_yaxes(gridcolor="#eef1f5", zeroline=False)
    return fig


def to_json(fig: go.Figure) -> dict:
    return json.loads(fig.to_json())


def _sample(df: pd.DataFrame, n: int = MAX_POINTS) -> pd.DataFrame:
    return df.sample(n, random_state=0) if len(df) > n else df


def histogram(s: pd.Series, title: str | None = None) -> dict:
    s = s.dropna()
    fig = go.Figure(go.Histogram(x=_sample(s.to_frame())[s.name], marker_color=NAVY, opacity=0.85, nbinsx=40,
                                 name=str(s.name)))
    return to_json(_layout(fig, title or f"Distribution of {s.name}", str(s.name), "Count"))


def distribution(s: pd.Series, title: str | None = None) -> dict:
    """Histogram (density) with a kernel density estimate overlay."""
    s = pd.to_numeric(s, errors="coerce").dropna()
    fig = go.Figure(go.Histogram(x=_sample(s.to_frame())[s.name], histnorm="probability density", marker_color=NAVY,
                                 opacity=0.55, nbinsx=40, name="Histogram"))
    if s.nunique() > 2 and s.std() > 0:
        xs = np.linspace(s.min(), s.max(), 200)
        kde = stats.gaussian_kde(s.sample(min(len(s), 5000), random_state=0))
        fig.add_trace(go.Scatter(x=xs, y=kde(xs), mode="lines", line={"color": TEAL, "width": 2}, name="KDE"))
    return to_json(_layout(fig, title or f"Distribution of {s.name}", str(s.name), "Density"))


def box(df: pd.DataFrame, cols: list[str], title: str = "Box plots") -> dict:
    fig = go.Figure()
    for i, c in enumerate(cols):
        fig.add_trace(go.Box(y=_sample(df[[c]].dropna())[c], name=str(c), marker_color=PALETTE[i % len(PALETTE)],
                             boxmean=True))
    fig.update_layout(showlegend=False)
    return to_json(_layout(fig, title))


def box_by(df: pd.DataFrame, value: str, group: str, title: str | None = None) -> dict:
    fig = go.Figure()
    top = df[group].value_counts().head(12).index
    for i, g in enumerate(top):
        fig.add_trace(go.Box(y=df.loc[df[group] == g, value].dropna(), name=str(g),
                             marker_color=PALETTE[i % len(PALETTE)]))
    fig.update_layout(showlegend=False)
    return to_json(_layout(fig, title or f"{value} by {group}", group, value))


def scatter(df: pd.DataFrame, x: str, y: str, color: str | None = None, trendline: bool = True,
            title: str | None = None) -> dict:
    d = _sample(df[[c for c in {x, y, color} if c]].dropna())
    fig = go.Figure()
    if color and d[color].nunique() <= 10:
        for i, (g, part) in enumerate(d.groupby(color)):
            fig.add_trace(go.Scattergl(x=part[x], y=part[y], mode="markers", name=str(g),
                                       marker={"color": PALETTE[i % len(PALETTE)], "size": 6, "opacity": 0.65}))
    else:
        fig.add_trace(go.Scattergl(x=d[x], y=d[y], mode="markers", name="Observations",
                                   marker={"color": NAVY, "size": 6, "opacity": 0.55}))
    if trendline and pd.api.types.is_numeric_dtype(d[x]) and pd.api.types.is_numeric_dtype(d[y]) and len(d) > 2 \
            and d[x].std() > 0:
        slope, intercept, r, *_ = stats.linregress(d[x], d[y])
        xs = np.linspace(d[x].min(), d[x].max(), 50)
        fig.add_trace(go.Scatter(x=xs, y=intercept + slope * xs, mode="lines", name=f"OLS fit (r={r:.2f})",
                                 line={"color": TEAL, "width": 2}))
    return to_json(_layout(fig, title or f"{y} vs {x}", x, y))


def bar(labels, values, title: str = "", x: str = "", y: str = "", horizontal: bool = False,
        colors: list[str] | None = None) -> dict:
    labels = [str(v) for v in labels]
    kw = dict(marker_color=colors or NAVY)
    trace = go.Bar(y=labels, x=list(values), orientation="h", **kw) if horizontal else go.Bar(x=labels, y=list(values), **kw)
    fig = go.Figure(trace)
    if horizontal:
        fig.update_yaxes(autorange="reversed")
    fig.update_layout(showlegend=False)
    return to_json(_layout(fig, title, x if not horizontal else y, y if not horizontal else x,
                           height=max(300, 26 * len(labels) + 80) if horizontal else 340))


def line(x, series: dict[str, list], title: str = "", xt: str = "", yt: str = "", bands: dict | None = None,
         dashed: set[str] | None = None) -> dict:
    fig = go.Figure()
    if bands:
        for name, (bx, lo, hi) in bands.items():
            fig.add_trace(go.Scatter(x=list(bx) + list(bx)[::-1], y=list(hi) + list(lo)[::-1], fill="toself",
                                     fillcolor="rgba(15,139,141,0.15)", line={"width": 0}, name=name,
                                     hoverinfo="skip"))
    for i, (name, vals) in enumerate(series.items()):
        xs = vals[0] if isinstance(vals, tuple) else x
        ys = vals[1] if isinstance(vals, tuple) else vals
        fig.add_trace(go.Scatter(x=list(xs), y=list(ys), mode="lines", name=name,
                                 line={"color": PALETTE[i % len(PALETTE)], "width": 2,
                                       "dash": "dash" if dashed and name in dashed else "solid"}))
    return to_json(_layout(fig, title, xt, yt))


def heatmap(matrix: pd.DataFrame, title: str = "Correlation matrix", zmin=-1, zmax=1) -> dict:
    fig = go.Figure(go.Heatmap(
        z=matrix.values.round(3), x=[str(c) for c in matrix.columns], y=[str(i) for i in matrix.index],
        zmin=zmin, zmax=zmax, colorscale=[[0, "#b45309"], [0.5, "#f8fafc"], [1, NAVY]],
        text=matrix.values.round(2), texttemplate="%{text}" if matrix.shape[0] <= 15 else None,
        hovertemplate="%{y} × %{x}: %{z}<extra></extra>"))
    n = matrix.shape[0]
    return to_json(_layout(fig, title, height=max(340, 28 * n + 120)))


def pair(df: pd.DataFrame, cols: list[str], color: str | None = None) -> dict:
    d = _sample(df[cols + ([color] if color else [])].dropna(), 1500)
    dims = [{"label": str(c), "values": d[c].tolist()} for c in cols]
    marker = {"size": 4, "opacity": 0.5, "color": NAVY}
    if color and d[color].nunique() <= 10:
        codes = pd.Categorical(d[color]).codes
        marker["color"] = [PALETTE[c % len(PALETTE)] for c in codes]
    fig = go.Figure(go.Splom(dimensions=dims, marker=marker, diagonal_visible=False, showupperhalf=False))
    return to_json(_layout(fig, "Pair plot", height=150 * len(cols) + 80))


def confusion(matrix, labels, title: str = "Confusion matrix") -> dict:
    labels = [str(l) for l in labels]
    m = np.asarray(matrix)
    fig = go.Figure(go.Heatmap(z=m, x=labels, y=labels, colorscale=[[0, "#f8fafc"], [1, NAVY]], text=m,
                               texttemplate="%{text}", showscale=False))
    fig.update_yaxes(autorange="reversed")
    return to_json(_layout(fig, title, "Predicted", "Actual"))


def roc(curves: dict[str, tuple], title: str = "ROC curve") -> dict:
    fig = go.Figure()
    for i, (name, (fpr, tpr)) in enumerate(curves.items()):
        fig.add_trace(go.Scatter(x=list(fpr), y=list(tpr), mode="lines", name=name,
                                 line={"color": PALETTE[i % len(PALETTE)], "width": 2}))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line={"dash": "dot", "color": "#a1a1aa"}))
    return to_json(_layout(fig, title, "False positive rate", "True positive rate"))


def contributions(features: list[str], values: list[float], title: str = "Feature contributions") -> dict:
    order = np.argsort(np.abs(values))[::-1][:15]
    f = [features[i] for i in order]
    v = [float(values[i]) for i in order]
    colors = [NAVY if x >= 0 else "#c08457" for x in v]
    return bar(f, v, title, "Contribution", "", horizontal=True, colors=colors)
