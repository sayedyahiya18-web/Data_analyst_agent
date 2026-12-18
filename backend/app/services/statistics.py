"""Statistical inference with assumption checks, effect sizes and plain-language interpretation."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.proportion import proportion_confint, proportions_ztest

from ..utils import fmt, jsonable, numeric_cols
from . import charts
from .ingestion import semantic_type


def _p(p):
    return "< 0.001" if p < 0.001 else f"= {p:.4f}"


def _sig(p, alpha):
    return p < alpha


def _normality(x: np.ndarray, label: str) -> dict:
    x = x[~np.isnan(x)]
    if len(x) < 8:
        return {"name": f"Normality of {label}", "passed": None, "detail": "Too few observations to test."}
    sample = x if len(x) <= 5000 else np.random.default_rng(0).choice(x, 5000, replace=False)
    stat, p = stats.shapiro(sample)
    passed = p >= 0.05 or len(x) >= 200  # CLT: large samples make t-tests robust
    detail = f"Shapiro–Wilk W = {stat:.3f}, p {_p(p)}"
    if p < 0.05 and len(x) >= 200:
        detail += " (non-normal, but n ≥ 200 so the test of means is robust by the CLT)"
    return {"name": f"Normality of {label}", "passed": bool(passed), "detail": detail}


def _cohen_d(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    return (np.mean(a) - np.mean(b)) / sp if sp > 0 else 0.0


def _d_label(d):
    d = abs(d)
    return "negligible" if d < 0.2 else "small" if d < 0.5 else "medium" if d < 0.8 else "large"


def _result(test, statistic, p, alpha, **kw):
    return {"test": test, "statistic": statistic, "p_value": p, "alpha": alpha,
            "significant": bool(p < alpha) if p is not None else None, **kw}


def _groups(df, value, group, levels=None):
    d = df[[value, group]].dropna()
    d[value] = pd.to_numeric(d[value], errors="coerce")
    d = d.dropna()
    if levels:
        d = d[d[group].astype(str).isin([str(l) for l in levels])]
    return {str(k): v[value].values for k, v in d.groupby(group, observed=True)}


# ---------------------------------------------------------------- recommendation

def recommend(df: pd.DataFrame, variables: list[str], question: str = "") -> list[dict]:
    """Recommend tests from the variable types (and optional question wording)."""
    q = question.lower()
    types = {v: semantic_type(df[v]) for v in variables}
    num = [v for v in variables if types[v] == "numeric"]
    cat = [v for v in variables if types[v] in ("categorical", "binary", "boolean")]
    recs = []
    if len(variables) == 1 and num:
        recs.append({"test": "one_sample_t", "params": {"value": num[0], "mu": 0},
                     "why": "Compare the mean of one numeric variable to a reference value."})
        recs.append({"test": "normality", "params": {"value": num[0]}, "why": "Check the distributional shape."})
        recs.append({"test": "confidence_interval", "params": {"value": num[0]},
                     "why": "Estimate the population mean with uncertainty."})
    if len(num) == 1 and len(cat) == 1:
        k = df[cat[0]].nunique()
        groups = _groups(df, num[0], cat[0])
        normal = all(_normality(g, "")["passed"] is not False for g in groups.values())
        if k == 2:
            recs.append({"test": "two_sample_t" if normal else "mann_whitney",
                         "params": {"value": num[0], "group": cat[0]},
                         "why": f"{num[0]} is numeric and {cat[0]} has 2 groups"
                                + ("." if normal else "; the data are non-normal so a rank-based test is safer.")})
            recs.append({"test": "ab_test", "params": {"metric": num[0], "group": cat[0]},
                         "why": "Treat the two groups as variants and estimate lift with frequentist and Bayesian methods."})
        elif k > 2:
            recs.append({"test": "anova" if normal else "kruskal", "params": {"value": num[0], "group": cat[0]},
                         "why": f"{num[0]} is numeric and {cat[0]} has {k} groups"
                                + ("." if normal else "; non-normal data favour Kruskal–Wallis.")})
    if len(cat) == 2:
        recs.append({"test": "chi_square", "params": {"a": cat[0], "b": cat[1]},
                     "why": "Two categorical variables: test for association with a contingency table."})
    if len(num) >= 2:
        recs.append({"test": "correlation", "params": {"x": num[0], "y": num[1]},
                     "why": "Two numeric variables: measure the strength of association."})
        recs.append({"test": "regression", "params": {"target": num[0], "predictors": num[1:]},
                     "why": f"Model {num[0]} as a function of the other variables, controlling for each."})
    if len(cat) == 1 and types[cat[0]] in ("binary", "boolean") and num and "regression" not in q:
        recs.append({"test": "regression", "params": {"target": cat[0], "predictors": num},
                     "why": f"{cat[0]} is binary: logistic regression estimates how predictors change its odds."})
    if any(w in q for w in ("bayes", "probability that", "posterior")) and recs:
        recs.insert(0, {"test": "bayesian", "params": recs[0]["params"],
                        "why": "Question asks for a probability statement; Bayesian estimation answers it directly."})
    return recs


# ---------------------------------------------------------------- tests

def run(df: pd.DataFrame, test: str, params: dict) -> dict:
    fn = TESTS.get(test)
    if not fn:
        raise ValueError(f"Unknown test '{test}'. Available: {', '.join(TESTS)}")
    alpha = float(params.get("alpha", 0.05))
    return jsonable(fn(df, params, alpha))


def one_sample_t(df, p, alpha):
    x = pd.to_numeric(df[p["value"]], errors="coerce").dropna().values
    mu = float(p.get("mu", 0))
    t, pv = stats.ttest_1samp(x, mu)
    ci = stats.t.interval(1 - alpha, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
    d = (x.mean() - mu) / x.std(ddof=1)
    return _result("One-sample t-test", t, pv, alpha, n=len(x), mean=x.mean(), ci=list(ci),
                   effect_size={"name": "Cohen's d", "value": d, "label": _d_label(d)},
                   assumptions=[_normality(x, p["value"]),
                                {"name": "Independent observations", "passed": None,
                                 "detail": "Cannot be verified from data; depends on how it was collected."}],
                   interpretation=f"The mean of {p['value']} is {fmt(x.mean())} (95% CI {fmt(ci[0])} to {fmt(ci[1])}). "
                                  + (f"This is significantly different from {fmt(mu)} (p {_p(pv)})."
                                     if pv < alpha else f"There is no significant evidence it differs from {fmt(mu)} "
                                                        f"(p {_p(pv)})."),
                   chart=charts.distribution(pd.Series(x, name=p["value"])))


def two_sample_t(df, p, alpha):
    g = _groups(df, p["value"], p["group"], p.get("levels"))
    if len(g) != 2:
        raise ValueError(f"t-test needs exactly 2 groups; '{p['group']}' has {len(g)}. Pass 'levels' to pick two.")
    (na, a), (nb, b) = g.items()
    lev_stat, lev_p = stats.levene(a, b)
    t, pv = stats.ttest_ind(a, b, equal_var=False)
    diff = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    dof = se ** 4 / ((a.var(ddof=1) / len(a)) ** 2 / (len(a) - 1) + (b.var(ddof=1) / len(b)) ** 2 / (len(b) - 1))
    ci = stats.t.interval(1 - alpha, dof, loc=diff, scale=se)
    d = _cohen_d(a, b)
    return _result("Welch two-sample t-test", t, pv, alpha, groups={na: {"n": len(a), "mean": a.mean()},
                                                                    nb: {"n": len(b), "mean": b.mean()}},
                   difference=diff, ci=list(ci),
                   effect_size={"name": "Cohen's d", "value": d, "label": _d_label(d)},
                   assumptions=[_normality(a, na), _normality(b, nb),
                                {"name": "Equal variances", "passed": bool(lev_p >= 0.05),
                                 "detail": f"Levene p {_p(lev_p)}. Welch's test does not require equal variances."}],
                   interpretation=f"Mean {p['value']} is {fmt(a.mean())} for '{na}' vs {fmt(b.mean())} for '{nb}' "
                                  f"(difference {fmt(diff)}, 95% CI {fmt(ci[0])} to {fmt(ci[1])}). "
                                  + ("The difference is statistically significant" if pv < alpha else
                                     "The difference is not statistically significant")
                                  + f" (p {_p(pv)}); the effect size is {_d_label(d)} (d = {d:.2f}).",
                   chart=charts.box_by(df, p["value"], p["group"]))


def paired_t(df, p, alpha):
    d = df[[p["a"], p["b"]]].apply(pd.to_numeric, errors="coerce").dropna()
    t, pv = stats.ttest_rel(d[p["a"]], d[p["b"]])
    diff = d[p["a"]] - d[p["b"]]
    ci = stats.t.interval(1 - alpha, len(diff) - 1, loc=diff.mean(), scale=stats.sem(diff))
    dz = diff.mean() / diff.std(ddof=1)
    return _result("Paired t-test", t, pv, alpha, n=len(d), mean_difference=diff.mean(), ci=list(ci),
                   effect_size={"name": "Cohen's dz", "value": dz, "label": _d_label(dz)},
                   assumptions=[_normality(diff.values, "differences")],
                   interpretation=f"On average {p['a']} exceeds {p['b']} by {fmt(diff.mean())} "
                                  f"(95% CI {fmt(ci[0])} to {fmt(ci[1])}, p {_p(pv)}).")


def mann_whitney(df, p, alpha):
    g = _groups(df, p["value"], p["group"], p.get("levels"))
    if len(g) != 2:
        raise ValueError("Mann–Whitney needs exactly 2 groups")
    (na, a), (nb, b) = g.items()
    u, pv = stats.mannwhitneyu(a, b, alternative="two-sided")
    r = 1 - 2 * u / (len(a) * len(b))  # rank-biserial
    return _result("Mann–Whitney U test", u, pv, alpha,
                   groups={na: {"n": len(a), "median": np.median(a)}, nb: {"n": len(b), "median": np.median(b)}},
                   effect_size={"name": "Rank-biserial r", "value": r,
                                "label": "small" if abs(r) < 0.3 else "medium" if abs(r) < 0.5 else "large"},
                   assumptions=[{"name": "Similar distribution shapes", "passed": None,
                                 "detail": "Required to interpret the result as a difference in medians."}],
                   interpretation=f"Median {p['value']} is {fmt(np.median(a))} for '{na}' vs {fmt(np.median(b))} for "
                                  f"'{nb}'. " + ("The distributions differ significantly" if pv < alpha else
                                                 "No significant difference was found") + f" (p {_p(pv)}).",
                   chart=charts.box_by(df, p["value"], p["group"]))


def anova(df, p, alpha):
    g = _groups(df, p["value"], p["group"])
    g = {k: v for k, v in g.items() if len(v) >= 2}
    if len(g) < 2:
        raise ValueError("ANOVA needs at least 2 groups with 2+ observations")
    f, pv = stats.f_oneway(*g.values())
    allv = np.concatenate(list(g.values()))
    ss_between = sum(len(v) * (v.mean() - allv.mean()) ** 2 for v in g.values())
    ss_total = ((allv - allv.mean()) ** 2).sum()
    eta2 = ss_between / ss_total if ss_total else 0
    lev_stat, lev_p = stats.levene(*g.values())
    posthoc = []
    if pv < alpha and len(g) > 2:
        d = df[[p["value"], p["group"]]].dropna()
        tk = pairwise_tukeyhsd(pd.to_numeric(d[p["value"]], errors="coerce"), d[p["group"]].astype(str), alpha=alpha)
        tbl = tk.summary().data
        posthoc = [dict(zip(tbl[0], row)) for row in tbl[1:]]
    return _result("One-way ANOVA", f, pv, alpha,
                   groups={k: {"n": len(v), "mean": v.mean(), "std": v.std(ddof=1)} for k, v in g.items()},
                   effect_size={"name": "η²", "value": eta2,
                                "label": "small" if eta2 < 0.06 else "medium" if eta2 < 0.14 else "large"},
                   assumptions=[*[_normality(v, k) for k, v in list(g.items())[:6]],
                                {"name": "Homogeneity of variance", "passed": bool(lev_p >= 0.05),
                                 "detail": f"Levene p {_p(lev_p)}" + ("" if lev_p >= 0.05 else
                                                                      ". Consider Welch ANOVA or Kruskal–Wallis.")}],
                   posthoc=posthoc,
                   interpretation=("Group means differ significantly" if pv < alpha else
                                   "No significant difference between group means")
                                  + f" (F = {f:.2f}, p {_p(pv)}); {p['group']} explains {100 * eta2:.1f}% of the "
                                    f"variance in {p['value']}."
                                  + (" Tukey HSD post-hoc comparisons show which pairs differ." if posthoc else ""),
                   chart=charts.box_by(df, p["value"], p["group"]))


def kruskal(df, p, alpha):
    g = _groups(df, p["value"], p["group"])
    h, pv = stats.kruskal(*g.values())
    n = sum(len(v) for v in g.values())
    eps2 = (h - len(g) + 1) / (n - len(g))
    return _result("Kruskal–Wallis H test", h, pv, alpha,
                   groups={k: {"n": len(v), "median": np.median(v)} for k, v in g.items()},
                   effect_size={"name": "ε²", "value": eps2,
                                "label": "small" if eps2 < 0.06 else "medium" if eps2 < 0.14 else "large"},
                   assumptions=[{"name": "Independent groups", "passed": None, "detail": "Depends on study design."}],
                   interpretation=("Distributions differ significantly across groups" if pv < alpha else
                                   "No significant difference across groups") + f" (H = {h:.2f}, p {_p(pv)}).",
                   chart=charts.box_by(df, p["value"], p["group"]))


def chi_square(df, p, alpha):
    ct = pd.crosstab(df[p["a"]], df[p["b"]])
    chi2, pv, dof, expected = stats.chi2_contingency(ct)
    n = ct.values.sum()
    v = np.sqrt(chi2 / (n * (min(ct.shape) - 1))) if min(ct.shape) > 1 else 0
    low_expected = (expected < 5).mean()
    extra = {}
    if ct.shape == (2, 2) and low_expected > 0:
        _, fp = stats.fisher_exact(ct.values)
        extra["fisher_exact_p"] = fp
    return _result("Chi-square test of independence", chi2, pv, alpha, dof=dof,
                   contingency={"index": [str(i) for i in ct.index], "columns": [str(c) for c in ct.columns],
                                "values": ct.values.tolist()},
                   effect_size={"name": "Cramér's V", "value": v,
                                "label": "weak" if v < 0.1 else "moderate" if v < 0.3 else "strong"},
                   assumptions=[{"name": "Expected counts ≥ 5", "passed": bool(low_expected <= 0.2),
                                 "detail": f"{100 * low_expected:.0f}% of cells have expected count < 5"
                                           + (" — results may be unreliable." if low_expected > 0.2 else ".")}],
                   interpretation=(f"{p['a']} and {p['b']} are significantly associated" if pv < alpha else
                                   f"No significant association between {p['a']} and {p['b']}")
                                  + f" (χ² = {chi2:.2f}, df = {dof}, p {_p(pv)}, Cramér's V = {v:.2f}).",
                   chart=charts.heatmap(ct.div(ct.sum(axis=1), axis=0).round(3), "Row proportions", 0, 1),
                   **extra)


def correlation(df, p, alpha):
    d = df[[p["x"], p["y"]]].apply(pd.to_numeric, errors="coerce").dropna()
    r, pv = stats.pearsonr(d[p["x"]], d[p["y"]])
    rho, sp = stats.spearmanr(d[p["x"]], d[p["y"]])
    z, se = np.arctanh(r), 1 / np.sqrt(len(d) - 3)
    zc = stats.norm.ppf(1 - alpha / 2)
    ci = [np.tanh(z - zc * se), np.tanh(z + zc * se)]
    cov = np.cov(d[p["x"]], d[p["y"]])[0, 1]
    return _result("Pearson correlation", r, pv, alpha, n=len(d), ci=ci, spearman={"rho": rho, "p_value": sp},
                   covariance=cov, effect_size={"name": "r²", "value": r ** 2,
                                                "label": f"{100 * r ** 2:.1f}% shared variance"},
                   assumptions=[_normality(d[p["x"]].values, p["x"]), _normality(d[p["y"]].values, p["y"]),
                                {"name": "Linearity", "passed": bool(abs(rho) - abs(r) < 0.15),
                                 "detail": f"Spearman ρ = {rho:.2f} vs Pearson r = {r:.2f}"}],
                   interpretation=f"r = {r:.2f} (95% CI {ci[0]:.2f} to {ci[1]:.2f}, p {_p(pv)}). "
                                  "Correlation measures association only — it does not show that one variable "
                                  "causes the other.",
                   chart=charts.scatter(df, p["x"], p["y"]))


def regression(df, p, alpha):
    target, preds = p["target"], list(p["predictors"])
    d = df[[target] + preds].dropna()
    binary = d[target].nunique() == 2
    def q(c):
        return f'Q("{c}")'
    terms = []
    for c in preds:
        terms.append(f"C({q(c)})" if not pd.api.types.is_numeric_dtype(d[c]) else q(c))
    if binary:
        levels = sorted(d[target].astype(str).unique())
        d = d.assign(**{target: (d[target].astype(str) == levels[1]).astype(int)})
        model = smf.logit(f"{q(target)} ~ {' + '.join(terms)}", d).fit(disp=0)
        kind = "Logistic regression"
    else:
        d[target] = pd.to_numeric(d[target], errors="coerce")
        model = smf.ols(f"{q(target)} ~ {' + '.join(terms)}", d).fit()
        kind = "OLS linear regression"
    ci = model.conf_int(alpha)
    coefs = [{"term": t.replace('Q("', "").replace('")', ""), "coef": model.params[t], "std_err": model.bse[t],
              "p_value": model.pvalues[t], "ci": [ci.loc[t, 0], ci.loc[t, 1]],
              **({"odds_ratio": float(np.exp(model.params[t]))} if binary else {})}
             for t in model.params.index]
    assumptions = []
    if not binary:
        resid = model.resid.values
        assumptions.append(_normality(resid, "residuals"))
        from statsmodels.stats.diagnostic import het_breuschpagan
        from statsmodels.stats.stattools import durbin_watson
        _, bp_p, _, _ = het_breuschpagan(model.resid, model.model.exog)
        assumptions.append({"name": "Homoscedasticity", "passed": bool(bp_p >= 0.05),
                            "detail": f"Breusch–Pagan p {_p(bp_p)}"})
        dw = durbin_watson(model.resid)
        assumptions.append({"name": "Independent residuals", "passed": bool(1.5 < dw < 2.5),
                            "detail": f"Durbin–Watson = {dw:.2f}"})
    num_preds = [c for c in preds if pd.api.types.is_numeric_dtype(d[c])]
    if len(num_preds) >= 2:
        from statsmodels.stats.outliers_influence import variance_inflation_factor
        X = sm.add_constant(d[num_preds].astype(float))
        vifs = {c: variance_inflation_factor(X.values, i + 1) for i, c in enumerate(num_preds)}
        worst = max(vifs.values())
        assumptions.append({"name": "No severe multicollinearity", "passed": bool(worst < 10),
                            "detail": "VIF: " + ", ".join(f"{k} {v:.1f}" for k, v in vifs.items())})
    sig = [c for c in coefs if c["term"] != "Intercept" and c["p_value"] < alpha]
    fit = (f"Pseudo R² = {model.prsquared:.3f}" if binary else
           f"R² = {model.rsquared:.3f}, adjusted R² = {model.rsquared_adj:.3f}")
    interp = f"{kind} of {target} on {len(preds)} predictor(s) (n = {len(d):,}). {fit}. "
    if sig:
        parts = []
        for c in sig[:5]:
            if binary:
                parts.append(f"{c['term']} (odds ×{c['odds_ratio']:.2f} per unit)")
            else:
                parts.append(f"{c['term']} ({'+' if c['coef'] > 0 else ''}{fmt(c['coef'])} per unit)")
        interp += "Significant predictors, holding others constant: " + "; ".join(parts) + "."
    else:
        interp += "No predictor is significant at the chosen level."
    out = _result(kind, float(model.fvalue) if not binary and model.fvalue is not None else float(model.llr),
                  float(model.f_pvalue) if not binary else float(model.llr_pvalue), alpha, n=len(d), coefficients=coefs,
                  r_squared=None if binary else model.rsquared, adj_r_squared=None if binary else model.rsquared_adj,
                  pseudo_r_squared=model.prsquared if binary else None, aic=model.aic, bic=model.bic,
                  assumptions=assumptions, interpretation=interp,
                  effect_size={"name": "Pseudo R²" if binary else "R²",
                               "value": model.prsquared if binary else model.rsquared, "label": ""})
    if not binary and len(num_preds) >= 1:
        out["chart"] = charts.scatter(pd.DataFrame({"Fitted": model.fittedvalues, "Residual": model.resid}),
                                      "Fitted", "Residual", trendline=False, title="Residuals vs fitted")
    return out


def confidence_interval(df, p, alpha):
    s = df[p["value"]].dropna()
    if p.get("kind") == "proportion" or semantic_type(df[p["value"]]) in ("binary", "boolean"):
        success = p.get("success")
        hits = int((s.astype(str) == str(success)).sum()) if success is not None else int(s.astype(float).sum())
        lo, hi = proportion_confint(hits, len(s), alpha=alpha, method="wilson")
        prop = hits / len(s)
        return _result("Wilson confidence interval for a proportion", prop, None, alpha, n=len(s), estimate=prop,
                       ci=[lo, hi], assumptions=[],
                       interpretation=f"Estimated proportion {100 * prop:.1f}% "
                                      f"({100 * (1 - alpha):.0f}% CI {100 * lo:.1f}% to {100 * hi:.1f}%).")
    x = pd.to_numeric(s, errors="coerce").dropna().values
    ci = stats.t.interval(1 - alpha, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
    rng = np.random.default_rng(0)
    boots = [rng.choice(x, len(x)).mean() for _ in range(2000)]
    bci = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return _result("Confidence interval for the mean", x.mean(), None, alpha, n=len(x), estimate=x.mean(),
                   ci=list(ci), bootstrap_ci=list(bci), assumptions=[_normality(x, p["value"])],
                   interpretation=f"Mean {p['value']} = {fmt(x.mean())}; {100 * (1 - alpha):.0f}% t-interval "
                                  f"{fmt(ci[0])} to {fmt(ci[1])} (bootstrap: {fmt(bci[0])} to {fmt(bci[1])}).")


def normality(df, p, alpha):
    x = pd.to_numeric(df[p["value"]], errors="coerce").dropna().values
    sample = x if len(x) <= 5000 else np.random.default_rng(0).choice(x, 5000, replace=False)
    w, pw = stats.shapiro(sample)
    k2, pk = stats.normaltest(x) if len(x) >= 20 else (np.nan, np.nan)
    fits = []
    for name, dist in (("normal", stats.norm), ("lognormal", stats.lognorm), ("exponential", stats.expon),
                       ("gamma", stats.gamma)):
        if name in ("lognormal", "gamma", "exponential") and (x <= 0).any():
            continue
        try:
            params = dist.fit(sample)
            ll = np.sum(dist.logpdf(sample, *params))
            ks = stats.kstest(sample, dist.cdf, args=params)
            fits.append({"distribution": name, "params": list(params), "aic": 2 * len(params) - 2 * ll,
                         "ks_stat": ks.statistic, "ks_p": ks.pvalue})
        except Exception:  # noqa: BLE001
            continue
    fits.sort(key=lambda f: f["aic"])
    return _result("Shapiro–Wilk normality test", w, pw, alpha, dagostino={"k2": k2, "p_value": pk},
                   skewness=stats.skew(x), kurtosis=stats.kurtosis(x), distribution_fits=fits,
                   assumptions=[],
                   interpretation=(f"{p['value']} is {'not ' if pw < alpha else ''}consistent with a normal "
                                   f"distribution (p {_p(pw)}). Best-fitting distribution by AIC: "
                                   f"{fits[0]['distribution'] if fits else 'n/a'}."),
                   chart=charts.distribution(pd.Series(x, name=p["value"])))


def bayesian(df, p, alpha):
    """Bayesian estimation. Binary outcome → Beta-Binomial; numeric → Bayesian bootstrap of the mean."""
    rng = np.random.default_rng(42)
    draws = 20000
    value = p.get("value") or p.get("metric")
    group = p.get("group")
    s = df[value]
    is_binary = semantic_type(s) in ("binary", "boolean")
    def posterior(x):
        if is_binary:
            x = pd.Series(x).astype(float)
            return rng.beta(1 + x.sum(), 1 + len(x) - x.sum(), draws)
        x = np.asarray(x, dtype=float)
        w = rng.dirichlet(np.ones(len(x)), min(draws, 4000))
        return w @ x
    if not group:
        post = posterior(s.dropna())
        lo, hi = np.quantile(post, [alpha / 2, 1 - alpha / 2])
        return _result("Bayesian estimation", float(post.mean()), None, alpha,
                       posterior={"mean": post.mean(), "credible_interval": [lo, hi]},
                       assumptions=[{"name": "Prior", "passed": None,
                                     "detail": "Uniform Beta(1,1)" if is_binary else
                                     "Non-informative (Bayesian bootstrap)"}],
                       interpretation=f"There is a {100 * (1 - alpha):.0f}% posterior probability that the "
                                      f"{'rate' if is_binary else 'mean'} of {value} lies between {fmt(lo)} and {fmt(hi)}.")
    if is_binary:
        s = s.astype(float)
    g = _groups(df.assign(**{value: s}), value, group, p.get("levels"))
    if len(g) != 2:
        raise ValueError("Bayesian comparison needs exactly 2 groups")
    (na, a), (nb, b) = g.items()
    pa, pb = posterior(a), posterior(b)
    k = min(len(pa), len(pb))
    diff = pb[:k] - pa[:k]
    prob = float((diff > 0).mean())
    lo, hi = np.quantile(diff, [alpha / 2, 1 - alpha / 2])
    lift = diff / np.where(pa[:k] == 0, np.nan, pa[:k])
    return _result("Bayesian comparison", float(diff.mean()), None, alpha,
                   posterior={na: {"mean": pa.mean()}, nb: {"mean": pb.mean()}, "difference_mean": diff.mean(),
                              "credible_interval": [lo, hi], "prob_b_greater": prob,
                              "expected_lift": float(np.nanmean(lift))},
                   assumptions=[{"name": "Prior", "passed": None,
                                 "detail": "Uniform Beta(1,1)" if is_binary else "Non-informative (Bayesian bootstrap)"}],
                   interpretation=f"Probability that '{nb}' has a higher {'rate' if is_binary else 'mean'} of "
                                  f"{value} than '{na}': {100 * prob:.1f}%. Expected difference {fmt(diff.mean())} "
                                  f"({100 * (1 - alpha):.0f}% credible interval {fmt(lo)} to {fmt(hi)}).")


def ab_test(df, p, alpha):
    metric, group = p["metric"], p["group"]
    s = df[metric]
    levels = p.get("levels") or [str(v) for v in df[group].dropna().unique()[:2]]
    d = df[df[group].astype(str).isin(levels)]
    if d[group].nunique() != 2:
        raise ValueError("A/B test needs exactly 2 variants")
    control, treat = p.get("control", levels[0]), [l for l in levels if l != p.get("control", levels[0])][0]
    binary = semantic_type(s) in ("binary", "boolean")
    out = {}
    if binary:
        x = d[metric].astype(float)
        ca = x[d[group].astype(str) == control]
        tb = x[d[group].astype(str) == treat]
        z, pv = proportions_ztest([tb.sum(), ca.sum()], [len(tb), len(ca)])
        rate_a, rate_b = ca.mean(), tb.mean()
        lift = (rate_b - rate_a) / rate_a if rate_a else None
        h = 2 * np.arcsin(np.sqrt(rate_b)) - 2 * np.arcsin(np.sqrt(rate_a))
        out = _result("A/B test (two-proportion z-test)", z, pv, alpha,
                      variants={control: {"n": len(ca), "rate": rate_a}, treat: {"n": len(tb), "rate": rate_b}},
                      lift=lift, effect_size={"name": "Cohen's h", "value": h, "label": _d_label(h)})
        desc = f"conversion {100 * rate_a:.2f}% → {100 * rate_b:.2f}%"
    else:
        r = two_sample_t(d.assign(**{group: d[group].astype(str)}), {"value": metric, "group": group,
                                                                     "levels": [control, treat]}, alpha)
        ma = d.loc[d[group].astype(str) == control, metric].mean()
        mb = d.loc[d[group].astype(str) == treat, metric].mean()
        lift = (mb - ma) / ma if ma else None
        out = {**r, "test": "A/B test (Welch t-test)", "lift": lift,
               "variants": {control: {"mean": ma}, treat: {"mean": mb}}}
        desc = f"mean {fmt(ma)} → {fmt(mb)}"
    bayes = bayesian(d.assign(**{group: d[group].astype(str)}),
                     {"value": metric, "group": group, "levels": [control, treat]}, alpha)
    # _groups orders groups by sorted key, so "b" is whichever variant sorts second.
    prob = bayes["posterior"]["prob_b_greater"]
    lo, hi = bayes["posterior"]["credible_interval"]
    if sorted([str(control), str(treat)])[1] != str(treat):
        prob, lo, hi = 1 - prob, -hi, -lo
    out["bayesian"] = {"prob_treatment_better": prob, "credible_interval_difference": [lo, hi]}
    out["assumptions"] = out.get("assumptions", []) + [
        {"name": "Random assignment", "passed": None, "detail": "Required for a causal interpretation of the lift."},
        {"name": "Sample size", "passed": bool(len(d) >= 100), "detail": f"n = {len(d):,} across both variants"}]
    out["interpretation"] = (f"Treatment '{treat}' vs control '{control}': {desc}"
                             + (f" (lift {100 * lift:+.1f}%)" if lift is not None else "") + ". "
                             + ("Statistically significant" if out["p_value"] < alpha else "Not statistically significant")
                             + f" (p {_p(out['p_value'])}). Bayesian probability that treatment is better: "
                               f"{100 * prob:.1f}%.")
    return out


def covariance(df, p, alpha):
    cols = p.get("columns") or numeric_cols(df)[:12]
    cov = df[cols].apply(pd.to_numeric, errors="coerce").cov()
    return {"test": "Covariance matrix", "statistic": None, "p_value": None, "alpha": alpha,
            "matrix": {"columns": cols, "values": cov.values.tolist()}, "assumptions": [],
            "interpretation": "Covariance is scale-dependent; use the correlation matrix to compare strength.",
            "chart": charts.heatmap(df[cols].apply(pd.to_numeric, errors="coerce").corr().round(3),
                                    "Correlation (scale-free view)")}


def sampling(df, p, alpha):
    method, n = p.get("method", "simple"), int(p.get("n", min(1000, len(df))))
    n = min(n, len(df))
    seed = int(p.get("seed", 42))
    if method == "simple":
        s = df.sample(n, random_state=seed)
    elif method == "systematic":
        step = max(1, len(df) // n)
        start = np.random.default_rng(seed).integers(0, step)
        s = df.iloc[start::step].head(n)
    elif method == "stratified":
        strata = p["strata"]
        frac = n / len(df)
        s = df.groupby(strata, group_keys=False, observed=True).apply(
            lambda g: g.sample(max(1, round(len(g) * frac)), random_state=seed))
    else:
        raise ValueError("method must be simple, systematic or stratified")
    comp = []
    for c in numeric_cols(df)[:8]:
        comp.append({"column": c, "population_mean": df[c].mean(), "sample_mean": s[c].mean(),
                     "relative_error": (s[c].mean() - df[c].mean()) / df[c].mean() if df[c].mean() else None})
    return {"test": f"{method.title()} random sample", "statistic": None, "p_value": None, "alpha": alpha,
            "n": len(s), "comparison": comp, "preview": {"columns": list(s.columns),
                                                         "rows": s.head(20).values.tolist()},
            "assumptions": [], "interpretation": f"Drew {len(s):,} rows using {method} sampling (seed {seed}). "
                                                  "Sample means are compared with the population below."}


TESTS = {
    "one_sample_t": one_sample_t, "two_sample_t": two_sample_t, "paired_t": paired_t,
    "mann_whitney": mann_whitney, "anova": anova, "kruskal": kruskal, "chi_square": chi_square,
    "correlation": correlation, "regression": regression, "confidence_interval": confidence_interval,
    "normality": normality, "bayesian": bayesian, "ab_test": ab_test, "covariance": covariance,
    "sampling": sampling,
}

TEST_CATALOG = [
    {"id": "one_sample_t", "name": "One-sample t-test", "params": ["value", "mu"]},
    {"id": "two_sample_t", "name": "Two-sample t-test (Welch)", "params": ["value", "group"]},
    {"id": "paired_t", "name": "Paired t-test", "params": ["a", "b"]},
    {"id": "mann_whitney", "name": "Mann–Whitney U", "params": ["value", "group"]},
    {"id": "anova", "name": "One-way ANOVA", "params": ["value", "group"]},
    {"id": "kruskal", "name": "Kruskal–Wallis", "params": ["value", "group"]},
    {"id": "chi_square", "name": "Chi-square independence", "params": ["a", "b"]},
    {"id": "correlation", "name": "Correlation", "params": ["x", "y"]},
    {"id": "regression", "name": "Regression (OLS / logistic)", "params": ["target", "predictors"]},
    {"id": "confidence_interval", "name": "Confidence interval", "params": ["value"]},
    {"id": "normality", "name": "Normality & distribution fit", "params": ["value"]},
    {"id": "bayesian", "name": "Bayesian estimation", "params": ["value", "group?"]},
    {"id": "ab_test", "name": "A/B test", "params": ["metric", "group", "control?"]},
    {"id": "covariance", "name": "Covariance matrix", "params": ["columns?"]},
    {"id": "sampling", "name": "Sampling", "params": ["method", "n", "strata?"]},
]
