"""AutoML: task detection, leakage-safe preprocessing, model search, tuning, evaluation and persistence."""
import re
import time
import uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cluster import DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, \
    RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, davies_bouldin_score, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score, roc_curve, silhouette_score)
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold, TimeSeriesSplit, cross_val_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ..config import get_settings
from ..utils import datetime_cols, fmt, jsonable
from . import charts
from .ingestion import semantic_type

settings = get_settings()
MAX_TRAIN_ROWS = 200_000
_TARGET_HINTS = re.compile(r"(churn|target|label|outcome|converted|conversion|default|fraud|is_|attrition|"
                           r"survived|class|revenue|sales|price|amount|y$)", re.I)
_OUTCOME_HINTS = re.compile(r"(churn|target|label|outcome|convert|default|fraud|attrition|survived|return|cancel|"
                            r"click|purchased|approved|^is_|_flag$)", re.I)

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except Exception:  # noqa: BLE001
    HAS_XGB = False


# ---------------------------------------------------------------- understanding

def suggest_target(df: pd.DataFrame) -> dict:
    cands = []
    for c in df.columns:
        sem = semantic_type(df[c])
        if sem in ("identifier", "text", "datetime"):
            continue
        score = 0
        if _OUTCOME_HINTS.search(c):
            score += 4  # outcome-like names (churn, returned, fraud...) are the strongest signal
        elif _TARGET_HINTS.search(c):
            score += 2
        if sem in ("binary", "boolean"):
            score += 2
        if df[c].isna().mean() < 0.05:
            score += 1
        cands.append((score, c))
    cands.sort(reverse=True)
    best = cands[0][1] if cands and cands[0][0] >= 4 else None
    return {"suggested": best, "task": detect_task(df, best) if best else "clustering",
            "candidates": [c for _, c in cands[:8]]}


def detect_task(df: pd.DataFrame, target: str | None) -> str:
    if not target:
        return "clustering"
    s = df[target].dropna()
    if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
        return "classification"
    n_unique = s.nunique()
    if n_unique <= 2 or (pd.api.types.is_integer_dtype(s) and n_unique <= 10 and n_unique / len(s) < 0.01):
        return "classification"
    return "regression"


class DatetimeExpander(BaseEstimator, TransformerMixin):
    """Expands datetime columns into numeric calendar features (fit-free, picklable)."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        return self

    def get_feature_names_out(self, input_features=None):
        cols = list(input_features if input_features is not None else self.feature_names_in_)
        # transform() drops date columns and appends the expansions at the end
        dates = [c for c in cols if c in (self.columns or [])]
        rest = [c for c in cols if c not in dates]
        return np.asarray(rest + [f"{c}__{p}" for c in dates for p in ("year", "month", "dow", "day")], dtype=object)

    def transform(self, X):
        X = X.copy()
        for c in self.columns or []:
            if c in X:
                s = pd.to_datetime(X[c], errors="coerce")
                X[f"{c}__year"] = s.dt.year
                X[f"{c}__month"] = s.dt.month
                X[f"{c}__dow"] = s.dt.dayofweek
                X[f"{c}__day"] = s.dt.day
                X = X.drop(columns=[c])
        return X


def select_features(df: pd.DataFrame, target: str | None, requested: list[str] | None = None) -> tuple[list[str], list[dict]]:
    """Choose usable features and record why others were excluded (incl. leakage checks)."""
    excluded = []
    cols = requested or [c for c in df.columns if c != target]
    feats = []
    y = df[target] if target else None
    for c in cols:
        if c == target:
            continue
        s = df[c]
        sem = semantic_type(s)
        if sem == "identifier":
            excluded.append({"column": c, "reason": "identifier (unique per row)"})
            continue
        if sem == "text":
            excluded.append({"column": c, "reason": "free text / high cardinality"})
            continue
        if s.isna().mean() > 0.6:
            excluded.append({"column": c, "reason": f"{100 * s.isna().mean():.0f}% missing"})
            continue
        if s.nunique(dropna=True) <= 1:
            excluded.append({"column": c, "reason": "constant"})
            continue
        if y is not None and pd.api.types.is_numeric_dtype(s) and pd.api.types.is_numeric_dtype(y):
            d = pd.concat([s, y], axis=1).dropna()
            if len(d) > 10 and d.iloc[:, 0].std() > 0 and d.iloc[:, 1].std() > 0:
                r = np.corrcoef(d.iloc[:, 0], d.iloc[:, 1])[0, 1]
                if abs(r) > 0.98:
                    excluded.append({"column": c, "reason": f"possible target leakage (|r| = {abs(r):.3f} with target)"})
                    continue
        if y is not None and not pd.api.types.is_numeric_dtype(s) and s.nunique() > 1:
            # A categorical feature that perfectly determines the target is suspicious.
            purity = df.groupby(c, observed=True)[target].nunique().max() if s.nunique() < len(df) * 0.5 else 2
            if purity == 1 and s.nunique() >= 2 and y.nunique() > 2:
                excluded.append({"column": c, "reason": "possible target leakage (perfectly determines target)"})
                continue
        feats.append(c)
    return feats, excluded


def build_preprocessor(df: pd.DataFrame, features: list[str]) -> Pipeline:
    dts = [c for c in features if pd.api.types.is_datetime64_any_dtype(df[c])]
    X = DatetimeExpander(dts).transform(df[features].head(50))
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
    cat = [c for c in X.columns if c not in num]
    ct = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("to_str", _ToStr()), ("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=25,
                                                   sparse_output=False))]), cat),
    ], remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("dates", DatetimeExpander(dts)), ("columns", ct)])


class _ToStr(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)

    def transform(self, X):
        return pd.DataFrame(X).astype(object).where(pd.DataFrame(X).notna(), np.nan).astype(str).replace(
            {"nan": np.nan, "<NA>": np.nan, "None": np.nan}).values


# ---------------------------------------------------------------- candidates

def _candidates(task: str, n: int, n_classes: int = 2) -> dict:
    if task == "classification":
        c = {
            "Logistic Regression": (LogisticRegression(max_iter=2000, class_weight="balanced"),
                                    {"model__C": np.logspace(-3, 2, 20)}),
            "Decision Tree": (DecisionTreeClassifier(random_state=0, class_weight="balanced"),
                              {"model__max_depth": [3, 4, 5, 6, 8, 10, None], "model__min_samples_leaf": [1, 5, 10, 20]}),
            "Random Forest": (RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1,
                                                     class_weight="balanced_subsample"),
                              {"model__max_depth": [None, 6, 10, 16], "model__min_samples_leaf": [1, 2, 5],
                               "model__max_features": ["sqrt", 0.5]}),
            "Gradient Boosting": (HistGradientBoostingClassifier(random_state=0),
                                  {"model__learning_rate": [0.03, 0.05, 0.1, 0.2], "model__max_depth": [None, 3, 6],
                                   "model__max_leaf_nodes": [15, 31, 63], "model__l2_regularization": [0, 0.1, 1]}),
        }
        if HAS_XGB:
            c["XGBoost"] = (XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=5, subsample=0.9,
                                          colsample_bytree=0.9, random_state=0, n_jobs=-1, verbosity=0,
                                          eval_metric="logloss"),
                            {"model__max_depth": [3, 4, 6, 8], "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
                             "model__n_estimators": [150, 300, 500], "model__subsample": [0.7, 0.9, 1.0]})
        if n <= 3000:
            c["Support Vector Machine"] = (SVC(probability=True, class_weight="balanced", random_state=0),
                                           {"model__C": np.logspace(-2, 2, 10), "model__gamma": ["scale", "auto"]})
        return c
    c = {
        "Ridge Regression": (Ridge(), {"model__alpha": np.logspace(-3, 3, 20)}),
        "Decision Tree": (DecisionTreeRegressor(random_state=0),
                          {"model__max_depth": [3, 4, 5, 6, 8, 10, None], "model__min_samples_leaf": [1, 5, 10, 20]}),
        "Random Forest": (RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1),
                          {"model__max_depth": [None, 6, 10, 16], "model__min_samples_leaf": [1, 2, 5],
                           "model__max_features": [1.0, "sqrt", 0.5]}),
        "Gradient Boosting": (HistGradientBoostingRegressor(random_state=0),
                              {"model__learning_rate": [0.03, 0.05, 0.1, 0.2], "model__max_depth": [None, 3, 6],
                               "model__max_leaf_nodes": [15, 31, 63], "model__l2_regularization": [0, 0.1, 1]}),
    }
    if HAS_XGB:
        c["XGBoost"] = (XGBRegressor(n_estimators=300, learning_rate=0.1, max_depth=5, subsample=0.9,
                                     colsample_bytree=0.9, random_state=0, n_jobs=-1, verbosity=0),
                        {"model__max_depth": [3, 4, 6, 8], "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
                         "model__n_estimators": [150, 300, 500], "model__subsample": [0.7, 0.9, 1.0]})
    if n <= 3000:
        c["Support Vector Machine"] = (SVR(), {"model__C": np.logspace(-2, 2, 10), "model__epsilon": [0.01, 0.1, 0.5]})
    return c


# ---------------------------------------------------------------- training

def train(df: pd.DataFrame, target: str | None, features: list[str] | None = None, task: str | None = None,
          algorithms: list[str] | None = None, tune: bool = True, test_size: float = 0.2, cv_folds: int = 5,
          progress=lambda f, m="": None, n_clusters: int | None = None) -> dict:
    t0 = time.time()
    task = task or detect_task(df, target)
    if task == "clustering":
        return train_clustering(df, features, progress, n_clusters)
    if target not in df.columns:
        raise ValueError(f"Target '{target}' not found")
    df = df[df[target].notna()].copy()
    feats, excluded = select_features(df, target, features)
    if not feats:
        raise ValueError("No usable features after exclusions: " + "; ".join(e["reason"] for e in excluded))
    notes = []
    if len(df) > MAX_TRAIN_ROWS:
        df = df.sample(MAX_TRAIN_ROWS, random_state=0)
        notes.append(f"Trained on a random sample of {MAX_TRAIN_ROWS:,} rows for speed.")

    # Validation strategy: time-ordered holdout if the data has a time axis (prevents look-ahead leakage).
    dts = datetime_cols(df)
    time_col = dts[0] if dts else None
    if time_col:
        df = df.sort_values(time_col)
        split = int(len(df) * (1 - test_size))
        train_df, test_df = df.iloc[:split], df.iloc[split:]
        strategy = f"Chronological holdout on {time_col} (last {int(test_size * 100)}% as test) + time-series CV"
        cv = TimeSeriesSplit(n_splits=min(cv_folds, 5))
    else:
        from sklearn.model_selection import train_test_split
        strat = df[target] if task == "classification" and df[target].value_counts().min() >= 2 else None
        train_df, test_df = train_test_split(df, test_size=test_size, random_state=42, stratify=strat)
        strategy = f"Random {'stratified ' if strat is not None else ''}holdout ({int(test_size * 100)}% test) + " \
                   f"{cv_folds}-fold {'stratified ' if task == 'classification' else ''}CV on training data"
        cv = StratifiedKFold(cv_folds, shuffle=True, random_state=0) if task == "classification" \
            else KFold(cv_folds, shuffle=True, random_state=0)

    Xtr, Xte = train_df[feats], test_df[feats]
    le = None
    if task == "classification":
        le = LabelEncoder().fit(df[target].astype(str))
        ytr, yte = le.transform(train_df[target].astype(str)), le.transform(test_df[target].astype(str))
        n_classes = len(le.classes_)
        if n_classes < 2:
            raise ValueError("Target has a single class")
        scoring = "roc_auc" if n_classes == 2 else "f1_weighted"
    else:
        ytr = pd.to_numeric(train_df[target], errors="coerce").values
        yte = pd.to_numeric(test_df[target], errors="coerce").values
        n_classes = 0
        scoring = "neg_root_mean_squared_error"

    pre = build_preprocessor(df, feats)
    cands = _candidates(task, len(Xtr), n_classes)
    if algorithms:
        cands = {k: v for k, v in cands.items() if k in algorithms} or cands
    leaderboard = []
    total = len(cands) + (2 if tune else 0) + 2
    step = 0
    for name, (est, _) in cands.items():
        progress(step / total, f"Cross-validating {name}")
        pipe = Pipeline([("pre", clone(pre)), ("model", clone(est))])
        t = time.time()
        try:
            scores = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring=scoring, n_jobs=-1, error_score="raise")
            leaderboard.append({"algorithm": name, "cv_score": float(np.mean(scores)), "cv_std": float(np.std(scores)),
                                "fit_seconds": round(time.time() - t, 2), "tuned": False})
        except Exception as e:  # noqa: BLE001
            leaderboard.append({"algorithm": name, "cv_score": None, "error": str(e)[:200], "tuned": False})
        step += 1
    ok = [r for r in leaderboard if r.get("cv_score") is not None]
    if not ok:
        raise RuntimeError("All candidate models failed: " + "; ".join(r.get("error", "") for r in leaderboard))
    ok.sort(key=lambda r: -r["cv_score"])

    best_name, best_pipe, best_params = ok[0]["algorithm"], None, {}
    if tune:
        tuned = []
        for r in ok[:2]:
            progress(step / total, f"Tuning {r['algorithm']}")
            est, grid = cands[r["algorithm"]]
            # 3-fold CV inside the search keeps tuning time bounded; final selection still uses the holdout.
            tune_cv = TimeSeriesSplit(3) if time_col else (StratifiedKFold(3, shuffle=True, random_state=1)
                                                          if task == "classification" else KFold(3, shuffle=True,
                                                                                                 random_state=1))
            search = RandomizedSearchCV(Pipeline([("pre", clone(pre)), ("model", clone(est))]), grid, n_iter=10,
                                        cv=tune_cv, scoring=scoring, random_state=0, n_jobs=-1, error_score=np.nan)
            search.fit(Xtr, ytr)
            r.update(tuned_cv_score=float(search.best_score_), best_params=jsonable(search.best_params_), tuned=True)
            tuned.append((search.best_score_, r["algorithm"], search.best_estimator_, search.best_params_))
            step += 1
        tuned.sort(key=lambda x: -x[0] if not np.isnan(x[0]) else np.inf)
        _, best_name, best_pipe, best_params = tuned[0]
    if best_pipe is None:
        best_pipe = Pipeline([("pre", clone(pre)), ("model", clone(cands[best_name][0]))]).fit(Xtr, ytr)

    progress(step / total, "Evaluating on holdout set")
    metrics, eval_charts, test_preds = _evaluate(task, best_pipe, Xte, yte, le)
    # Holdout score for every candidate (refit on full train) gives an honest comparison table.
    for r in leaderboard:
        if r.get("cv_score") is None:
            continue
        try:
            p = best_pipe if r["algorithm"] == best_name else \
                Pipeline([("pre", clone(pre)), ("model", clone(cands[r["algorithm"]][0]))]).fit(Xtr, ytr)
            r["test_score"] = _primary(task, p, Xte, yte, n_classes)
        except Exception:  # noqa: BLE001
            r["test_score"] = None
    step += 1
    progress(step / total, "Computing feature importance")
    sample = Xte.sample(min(len(Xte), 1500), random_state=0)
    ys = yte[Xte.index.get_indexer(sample.index)]
    pi = permutation_importance(best_pipe, sample, ys, n_repeats=5, random_state=0,
                                scoring="roc_auc" if scoring == "roc_auc" else
                                ("f1_weighted" if task == "classification" else "r2"))
    importance = sorted([{"feature": f, "importance": float(m), "std": float(s)}
                         for f, m, s in zip(feats, pi.importances_mean, pi.importances_std)],
                        key=lambda x: -x["importance"])
    eval_charts.append({"id": "importance", "title": "Permutation feature importance (holdout)",
                        "figure": charts.bar([i["feature"] for i in importance[:15]],
                                             [i["importance"] for i in importance[:15]], "", "", "Importance",
                                             horizontal=True)})
    lb_sorted = sorted(leaderboard, key=lambda r: -(r.get("tuned_cv_score") or r.get("cv_score") or -1e18))
    eval_charts.insert(0, {"id": "leaderboard", "title": f"Model comparison (CV {scoring})",
                           "figure": charts.bar([r["algorithm"] for r in lb_sorted if r.get("cv_score") is not None],
                                                [r.get("tuned_cv_score") or r["cv_score"] for r in lb_sorted
                                                 if r.get("cv_score") is not None], "", "", scoring, horizontal=True)})

    # Baseline for monitoring/drift: training feature distributions and prediction distribution.
    baseline = feature_baseline(train_df[feats])
    train_pred = best_pipe.predict(Xtr.head(5000))
    if le is not None:  # store decoded labels so monitoring compares like with like
        train_pred = le.inverse_transform(train_pred.astype(int))
    path = Path(settings.data_dir) / "models" / f"{uuid.uuid4().hex}.joblib"
    joblib.dump({"pipeline": best_pipe, "task": task, "target": target, "features": feats,
                 "classes": list(le.classes_) if le is not None else None, "time_col": time_col}, path)

    explanation = _model_doc(task, target, best_name, metrics, strategy, excluded, importance, notes)
    progress(1.0, "Done")
    return jsonable({
        "task": task, "target": target, "features": feats, "excluded_features": excluded,
        "algorithm": best_name, "best_params": best_params, "metrics": metrics, "leaderboard": lb_sorted,
        "validation": strategy, "scoring": scoring, "importance": importance, "charts": eval_charts,
        "path": str(path), "classes": list(le.classes_) if le is not None else None,
        "baseline": baseline, "train_prediction_dist": _dist(train_pred), "test_predictions": test_preds,
        "n_train": len(train_df), "n_test": len(test_df), "notes": notes, "documentation": explanation,
        "train_seconds": round(time.time() - t0, 1), "time_col": time_col,
    })


def _primary(task, pipe, X, y, n_classes):
    if task == "classification":
        if n_classes == 2 and hasattr(pipe, "predict_proba"):
            return float(roc_auc_score(y, pipe.predict_proba(X)[:, 1]))
        return float(f1_score(y, pipe.predict(X), average="weighted"))
    return float(-np.sqrt(mean_squared_error(y, pipe.predict(X))))


def _evaluate(task, pipe, X, y, le):
    out_charts = []
    pred = pipe.predict(X)
    if task == "classification":
        labels = list(le.classes_)
        avg = "binary" if len(labels) == 2 else "weighted"
        m = {"accuracy": accuracy_score(y, pred),
             "precision": precision_score(y, pred, average=avg, zero_division=0),
             "recall": recall_score(y, pred, average=avg, zero_division=0),
             "f1": f1_score(y, pred, average=avg, zero_division=0)}
        baseline_acc = float(pd.Series(y).value_counts(normalize=True).max())
        m["baseline_accuracy"] = baseline_acc
        if hasattr(pipe, "predict_proba"):
            proba = pipe.predict_proba(X)
            if len(labels) == 2:
                m["roc_auc"] = roc_auc_score(y, proba[:, 1])
                fpr, tpr, _ = roc_curve(y, proba[:, 1])
                idx = np.linspace(0, len(fpr) - 1, min(len(fpr), 200)).astype(int)
                out_charts.append({"id": "roc", "title": f"ROC curve (AUC {m['roc_auc']:.3f})",
                                   "figure": charts.roc({"Model": (fpr[idx], tpr[idx])}, "")})
            else:
                try:
                    m["roc_auc"] = roc_auc_score(y, proba, multi_class="ovr", average="weighted")
                except ValueError:
                    pass
        cm = confusion_matrix(y, pred, labels=range(len(labels)))
        m["confusion_matrix"] = {"labels": labels, "matrix": cm.tolist()}
        out_charts.append({"id": "cm", "title": "Confusion matrix (holdout)", "figure": charts.confusion(cm, labels, "")})
        preds = {"actual": [labels[i] for i in y[:500]], "predicted": [labels[i] for i in pred[:500]]}
    else:
        rmse = float(np.sqrt(mean_squared_error(y, pred)))
        m = {"mae": mean_absolute_error(y, pred), "mse": mean_squared_error(y, pred), "rmse": rmse,
             "r2": r2_score(y, pred), "baseline_rmse": float(np.sqrt(np.mean((y - np.mean(y)) ** 2)))}
        nz = np.abs(y) > 1e-9
        if nz.mean() > 0.9:
            m["mape"] = float(np.mean(np.abs((y[nz] - pred[nz]) / y[nz])))
        resid = y - pred
        m["residual_std"] = float(np.std(resid, ddof=1))
        # Split-conformal style: empirical holdout residual quantiles give distribution-free intervals.
        m["residual_quantiles"] = {str(q): float(np.quantile(resid, q)) for q in (0.025, 0.05, 0.1, 0.9, 0.95, 0.975)}
        d = pd.DataFrame({"Actual": y, "Predicted": pred})
        out_charts.append({"id": "pva", "title": f"Predicted vs actual (R² {m['r2']:.3f})",
                           "figure": charts.scatter(d, "Actual", "Predicted", title="")})
        out_charts.append({"id": "resid", "title": "Residual distribution",
                           "figure": charts.distribution(pd.Series(resid, name="Residual"), "")})
        preds = {"actual": y[:500].tolist(), "predicted": pred[:500].tolist()}
    return jsonable(m), out_charts, preds


def feature_baseline(X: pd.DataFrame) -> dict:
    base = {}
    for c in X.columns:
        s = X[c]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            v = pd.to_numeric(s, errors="coerce").dropna()
            if v.empty:
                continue
            edges = np.unique(np.quantile(v, np.linspace(0, 1, 11)))
            base[c] = {"type": "numeric", "edges": edges.tolist(), "mean": float(v.mean()), "std": float(v.std()),
                       "missing": float(s.isna().mean()),
                       "sample": v.sample(min(len(v), 2000), random_state=0).tolist()}
        elif pd.api.types.is_datetime64_any_dtype(s):
            continue
        else:
            freq = s.astype(str).value_counts(normalize=True).head(30)
            base[c] = {"type": "categorical", "freq": freq.to_dict(), "missing": float(s.isna().mean())}
    return jsonable(base)


def _dist(pred) -> dict:
    p = pd.Series(pred)
    if pd.api.types.is_numeric_dtype(p) and p.nunique() > 20:
        return {"type": "numeric", "mean": float(p.mean()), "std": float(p.std()),
                "quantiles": p.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).tolist()}
    return {"type": "categorical", "freq": p.astype(str).value_counts(normalize=True).to_dict()}


def _model_doc(task, target, algo, metrics, strategy, excluded, importance, notes) -> str:
    top = ", ".join(i["feature"] for i in importance[:5] if i["importance"] > 0)
    if task == "classification":
        perf = (f"accuracy {metrics['accuracy']:.3f} (majority-class baseline {metrics['baseline_accuracy']:.3f}), "
                f"F1 {metrics['f1']:.3f}" + (f", ROC-AUC {metrics['roc_auc']:.3f}" if "roc_auc" in metrics else ""))
    else:
        perf = (f"R² {metrics['r2']:.3f}, RMSE {fmt(metrics['rmse'])} (predicting the mean gives RMSE "
                f"{fmt(metrics['baseline_rmse'])}), MAE {fmt(metrics['mae'])}")
    doc = (f"{algo} {task} model predicting '{target}'. Validation: {strategy}. Holdout performance: {perf}. "
           f"Most influential features (permutation importance): {top or 'none stood out'}.")
    if excluded:
        doc += " Excluded features: " + "; ".join(f"{e['column']} ({e['reason']})" for e in excluded[:8]) + "."
    if notes:
        doc += " " + " ".join(notes)
    return doc


# ---------------------------------------------------------------- clustering

def train_clustering(df: pd.DataFrame, features: list[str] | None, progress, n_clusters: int | None = None) -> dict:
    feats, excluded = select_features(df, None, features)
    data = df[feats].dropna(how="all")
    if len(data) > 50_000:
        data = data.sample(50_000, random_state=0)
    pre = build_preprocessor(data, feats)
    X = pre.fit_transform(data)
    sample_idx = np.random.default_rng(0).choice(len(X), min(len(X), 5000), replace=False)
    results = []
    ks = [n_clusters] if n_clusters else list(range(2, 9))
    for i, k in enumerate(ks):
        progress(i / (len(ks) + 2), f"K-means with k={k}")
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
        sil = silhouette_score(X[sample_idx], km.labels_[sample_idx])
        results.append({"algorithm": "K-means", "k": k, "silhouette": float(sil),
                        "davies_bouldin": float(davies_bouldin_score(X, km.labels_)),
                        "inertia": float(km.inertia_), "model": km})
    best = max(results, key=lambda r: r["silhouette"])
    progress(0.85, "DBSCAN")
    dbs = None
    try:
        nn = NearestNeighbors(n_neighbors=min(10, len(X) - 1)).fit(X[sample_idx])
        dist = np.sort(nn.kneighbors(X[sample_idx])[0][:, -1])
        eps = float(np.quantile(dist, 0.9))
        db = DBSCAN(eps=eps, min_samples=10).fit(X[sample_idx])
        labs = db.labels_
        n_c = len(set(labs)) - (1 if -1 in labs else 0)
        if n_c >= 2:
            mask = labs != -1
            dbs = {"algorithm": "DBSCAN", "eps": eps, "clusters": n_c, "noise_fraction": float((~mask).mean()),
                   "silhouette": float(silhouette_score(X[sample_idx][mask], labs[mask])),
                   "davies_bouldin": float(davies_bouldin_score(X[sample_idx][mask], labs[mask]))}
    except Exception:  # noqa: BLE001
        dbs = None
    labels = best["model"].labels_
    pca = PCA(n_components=2, random_state=0).fit(X)
    pts = pca.transform(X[sample_idx])
    viz = pd.DataFrame({"PC1": pts[:, 0], "PC2": pts[:, 1], "Cluster": [f"Cluster {l}" for l in labels[sample_idx]]})
    profile = data.assign(cluster=labels)
    num = [c for c in feats if pd.api.types.is_numeric_dtype(data[c])]
    prof = profile.groupby("cluster")[num].mean() if num else pd.DataFrame()
    sizes = profile["cluster"].value_counts().sort_index()
    descriptions = []
    overall = data[num].mean() if num else pd.Series(dtype=float)
    overall_std = data[num].std().replace(0, 1) if num else pd.Series(dtype=float)
    for cl in sizes.index:
        z = ((prof.loc[cl] - overall) / overall_std).sort_values() if num else pd.Series(dtype=float)
        hi = [f"high {k}" for k, v in z[::-1].items() if v > 0.5][:3]
        lo = [f"low {k}" for k, v in z.items() if v < -0.5][:3]
        descriptions.append({"cluster": int(cl), "size": int(sizes[cl]), "share": float(sizes[cl] / len(profile)),
                             "traits": hi + lo})
    pipe = Pipeline([("pre", pre), ("model", best["model"])])
    path = Path(settings.data_dir) / "models" / f"{uuid.uuid4().hex}.joblib"
    joblib.dump({"pipeline": pipe, "task": "clustering", "target": None, "features": feats, "classes": None,
                 "time_col": None}, path)
    elbow = charts.line([r["k"] for r in results], {"Silhouette": [r["silhouette"] for r in results]}, "",
                        "k (clusters)", "Silhouette")
    metrics = {"silhouette": best["silhouette"], "davies_bouldin": best["davies_bouldin"], "k": best["k"],
               "explained_variance_2d": float(pca.explained_variance_ratio_.sum())}
    doc = (f"K-means clustering with k={best['k']} chosen by silhouette score ({best['silhouette']:.3f}; "
           f"Davies–Bouldin {best['davies_bouldin']:.3f}). "
           + ("DBSCAN found " + f"{dbs['clusters']} density-based clusters with {100 * dbs['noise_fraction']:.0f}% noise. "
              if dbs else "")
           + "Silhouette above 0.5 indicates well-separated clusters; below 0.25 suggests weak structure.")
    return jsonable({
        "task": "clustering", "target": None, "features": feats, "excluded_features": excluded,
        "algorithm": "K-means", "best_params": {"n_clusters": best["k"]}, "metrics": metrics,
        "leaderboard": [{k: v for k, v in r.items() if k != "model"} for r in results] + ([dbs] if dbs else []),
        "validation": "Internal validity indices (silhouette, Davies–Bouldin) on a 5,000-row sample",
        "importance": [], "path": str(path), "classes": None, "baseline": feature_baseline(data[feats]),
        "cluster_profiles": {"columns": num, "rows": prof.round(4).reset_index().values.tolist()} if num else None,
        "cluster_descriptions": descriptions, "documentation": doc, "notes": [],
        "charts": [{"id": "pca", "title": "Clusters (PCA projection)",
                    "figure": charts.scatter(viz, "PC1", "PC2", color="Cluster", trendline=False, title="")},
                   {"id": "elbow", "title": "Silhouette by k", "figure": elbow},
                   {"id": "sizes", "title": "Cluster sizes",
                    "figure": charts.bar([f"Cluster {i}" for i in sizes.index], sizes.values.tolist(), "", "",
                                         "Rows")}],
    })


# ---------------------------------------------------------------- loading / predicting

def load(path: str) -> dict:
    return joblib.load(path)


def predict(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    feats = bundle["features"]
    missing = [f for f in feats if f not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required features: {missing}")
    X = df[feats]
    pipe = bundle["pipeline"]
    out = pd.DataFrame(index=df.index)
    if bundle["task"] == "clustering":
        out["cluster"] = pipe.predict(X)
        return out
    pred = pipe.predict(X)
    if bundle["task"] == "classification":
        classes = bundle["classes"]
        out["prediction"] = [classes[int(i)] for i in pred]
        if hasattr(pipe, "predict_proba"):
            proba = pipe.predict_proba(X)
            out["confidence"] = proba.max(axis=1)
            for i, c in enumerate(classes):
                out[f"p_{c}"] = proba[:, i]
    else:
        out["prediction"] = pred
    return out
