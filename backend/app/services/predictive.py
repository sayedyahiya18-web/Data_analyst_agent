"""Forecasting, model-based prediction with uncertainty, and anomaly/fraud scoring."""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from ..utils import fmt, jsonable, numeric_cols
from . import automl, charts

_FREQ_NAMES = {"D": "daily", "W": "weekly", "MS": "monthly", "QS": "quarterly", "YS": "yearly"}
_SEASON = {"D": 7, "W": 52, "MS": 12, "QS": 4, "YS": 1}


def _infer_freq(idx: pd.DatetimeIndex) -> str:
    span = (idx.max() - idx.min()).days
    n = idx.nunique()
    if n < 2:
        raise ValueError("Need at least two distinct dates to forecast")
    avg_gap = span / max(n - 1, 1)
    if avg_gap <= 2:
        # Daily business data is noisy; aggregate to weeks/months for long histories.
        return "D" if span <= 180 else "W" if span <= 3 * 365 else "MS"
    if avg_gap <= 10:
        return "W"
    if avg_gap <= 45:
        return "MS"
    if avg_gap <= 120:
        return "QS"
    return "YS"


def prepare_series(df: pd.DataFrame, date_col: str, value_col: str, freq: str | None, agg: str) -> tuple[pd.Series, str]:
    d = df[[date_col, value_col]].copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
    d = d.dropna()
    if d.empty:
        raise ValueError("No valid (date, value) pairs")
    freq = freq or _infer_freq(pd.DatetimeIndex(d[date_col]))
    s = d.set_index(date_col)[value_col].resample(freq).agg(agg)
    if agg == "sum":
        # resample.sum gives 0 for empty periods; keep them only if they're inside the observed range.
        pass
    s = s.astype(float)
    if s.isna().any():
        s = s.interpolate(limit_direction="both")
    return s, freq


def _fit_models(train: pd.Series, freq: str):
    m = _SEASON.get(freq, 1)
    seasonal = m > 1 and len(train) >= 2 * m + 2
    cands = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            cands["Holt-Winters (ETS)"] = ExponentialSmoothing(
                train, trend="add", damped_trend=True, seasonal="add" if seasonal else None,
                seasonal_periods=m if seasonal else None, initialization_method="estimated").fit()
        except Exception:  # noqa: BLE001
            pass
        for order in ((1, 1, 1), (0, 1, 1), (2, 1, 1)):
            try:
                sord = (1, 0, 1, m) if seasonal else (0, 0, 0, 0)
                cands[f"SARIMA{order}{sord if seasonal else ''}"] = SARIMAX(
                    train, order=order, seasonal_order=sord, enforce_stationarity=False,
                    enforce_invertibility=False).fit(disp=False)
            except Exception:  # noqa: BLE001
                continue
    return cands


def _forecast(model, steps: int, alpha: float):
    if hasattr(model, "get_forecast"):
        f = model.get_forecast(steps)
        ci = f.conf_int(alpha=alpha)
        return f.predicted_mean.values, ci.iloc[:, 0].values, ci.iloc[:, 1].values
    mean = model.forecast(steps).values
    sims = model.simulate(steps, repetitions=500, error="add", random_errors="bootstrap")
    lo = np.quantile(sims.values, alpha / 2, axis=1)
    hi = np.quantile(sims.values, 1 - alpha / 2, axis=1)
    return mean, lo, hi


def forecast(df: pd.DataFrame, date_col: str, value_col: str, horizon: int = 12, freq: str | None = None,
             agg: str = "sum", alpha: float = 0.05) -> dict:
    s, freq = prepare_series(df, date_col, value_col, freq, agg)
    if len(s) < 8:
        raise ValueError(f"Only {len(s)} {_FREQ_NAMES.get(freq, freq)} periods available; need at least 8")
    k = max(2, min(horizon, len(s) // 4))
    train, test = s.iloc[:-k], s.iloc[-k:]
    backtest = []
    for name, model in _fit_models(train, freq).items():
        try:
            pred, lo, hi = _forecast(model, k, alpha)
        except Exception:  # noqa: BLE001
            continue
        err = test.values - pred
        nz = np.abs(test.values) > 1e-9
        backtest.append({"model": name, "mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
                         "mape": float(np.mean(np.abs(err[nz] / test.values[nz]))) if nz.any() else None,
                         "coverage": float(np.mean((test.values >= lo) & (test.values <= hi))),
                         "_pred": pred})
    naive = np.repeat(train.iloc[-1], k)
    naive_mae = float(np.mean(np.abs(test.values - naive)))
    if not backtest:
        raise RuntimeError("All forecasting models failed to fit")
    backtest.sort(key=lambda r: r["mae"])
    best = backtest[0]
    final = _fit_models(s, freq).get(best["model"])
    if final is None:
        raise RuntimeError("Could not refit the selected model on the full series")
    mean, lo, hi = _forecast(final, horizon, alpha)
    future = pd.date_range(s.index[-1], periods=horizon + 1, freq=freq)[1:]
    hist_x = s.index.strftime("%Y-%m-%d").tolist()
    fut_x = future.strftime("%Y-%m-%d").tolist()
    fig = charts.line(None, {
        "Observed": (hist_x, s.values.tolist()),
        "Backtest": (test.index.strftime("%Y-%m-%d").tolist(), best["_pred"].tolist()),
        "Forecast": (fut_x, mean.tolist()),
    }, "", date_col, value_col, bands={f"{int((1 - alpha) * 100)}% interval": (fut_x, lo.tolist(), hi.tolist())},
        dashed={"Forecast", "Backtest"})
    skill = 1 - best["mae"] / naive_mae if naive_mae else None
    last_period = s.iloc[-min(horizon, len(s)):].sum() if agg == "sum" else s.iloc[-min(horizon, len(s)):].mean()
    next_period = mean.sum() if agg == "sum" else mean.mean()
    change = (next_period - last_period) / abs(last_period) if last_period else None
    summary = (f"{best['model']} selected by backtest on the last {k} {_FREQ_NAMES.get(freq, freq)} periods "
               f"(MAE {fmt(best['mae'])}" + (f", MAPE {100 * best['mape']:.1f}%" if best["mape"] is not None else "")
               + f"; naive last-value MAE {fmt(naive_mae)}). ")
    if skill is not None:
        summary += (f"It is {100 * skill:.0f}% more accurate than the naive baseline. " if skill > 0 else
                    "It does not beat the naive baseline, so treat the forecast with caution. ")
    if change is not None:
        summary += (f"Forecast {'total' if agg == 'sum' else 'average'} for the next {horizon} periods: "
                    f"{fmt(next_period)} ({100 * change:+.1f}% vs the previous {horizon}). ")
    summary += f"Shaded band shows the {int((1 - alpha) * 100)}% prediction interval; it widens with the horizon."
    for r in backtest:
        r.pop("_pred", None)
    return jsonable({
        "frequency": freq, "frequency_name": _FREQ_NAMES.get(freq, freq), "model": best["model"],
        "backtest": backtest, "naive_mae": naive_mae, "skill_vs_naive": skill,
        "history": {"dates": hist_x, "values": s.values.tolist()},
        "forecast": [{"date": d, "prediction": m, "lower": l, "upper": h} for d, m, l, h in zip(fut_x, mean, lo, hi)],
        "chart": fig, "summary": summary, "simulated": False,
    })


def predict_with_model(bundle: dict, model_metrics: dict, df: pd.DataFrame, alpha: float = 0.1) -> dict:
    out = automl.predict(bundle, df)
    if bundle["task"] == "regression":
        rq = model_metrics.get("residual_quantiles") or {}
        lo_q, hi_q = rq.get(str(alpha / 2)), rq.get(str(1 - alpha / 2))
        if lo_q is not None and hi_q is not None:
            out["lower"] = out["prediction"] + lo_q
            out["upper"] = out["prediction"] + hi_q
        elif model_metrics.get("residual_std"):
            z = 1.645 if alpha == 0.1 else 1.96
            out["lower"] = out["prediction"] - z * model_metrics["residual_std"]
            out["upper"] = out["prediction"] + z * model_metrics["residual_std"]
    result = pd.concat([df.reset_index(drop=True), out.reset_index(drop=True)], axis=1)
    summary = {}
    if bundle["task"] == "classification":
        summary["distribution"] = out["prediction"].value_counts().to_dict()
        if "confidence" in out:
            summary["mean_confidence"] = float(out["confidence"].mean())
            summary["low_confidence_rows"] = int((out["confidence"] < 0.6).sum())
    elif bundle["task"] == "regression":
        summary.update(mean=float(out["prediction"].mean()), total=float(out["prediction"].sum()),
                       min=float(out["prediction"].min()), max=float(out["prediction"].max()))
    else:
        summary["distribution"] = out["cluster"].value_counts().to_dict()
    return jsonable({"rows": result, "summary": summary, "interval_level": 1 - alpha})


def anomaly_scores(df: pd.DataFrame, columns: list[str] | None = None, contamination: float = 0.02) -> dict:
    from sklearn.ensemble import IsolationForest
    cols = columns or numeric_cols(df)
    if not cols:
        raise ValueError("Anomaly detection needs numeric columns")
    X = df[cols].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median())
    iso = IsolationForest(contamination=contamination, random_state=0, n_estimators=200).fit(X)
    score = -iso.score_samples(X)
    flag = iso.predict(X) == -1
    z = ((X - X.mean()) / X.std().replace(0, 1)).abs()
    reasons = [", ".join(f"{c} ({'high' if X.iloc[i][c] > X[c].mean() else 'low'})"
                         for c in z.iloc[i].sort_values(ascending=False).index[:3] if z.iloc[i][c] > 2) or
               "unusual combination of values" for i in range(len(X))]
    res = df.assign(anomaly_score=score, is_anomaly=flag, anomaly_reason=reasons)
    top = res.sort_values("anomaly_score", ascending=False).head(100)
    pca_df = pd.DataFrame({"Score": score, "Index": np.arange(len(score)),
                           "Status": np.where(flag, "Anomaly", "Normal")})
    return jsonable({"n_anomalies": int(flag.sum()), "rate": float(flag.mean()), "columns": cols,
                     "top": top.to_dict(orient="records"), "chart": charts.scatter(pca_df, "Index", "Score", color="Status", trendline=False,
                                                         title=""),
                     "summary": f"Isolation Forest flagged {int(flag.sum()):,} of {len(df):,} rows "
                                f"({100 * flag.mean():.1f}%) as anomalous using {len(cols)} numeric variables. "
                                "Each flagged row lists the variables most responsible (|z| > 2)."})
