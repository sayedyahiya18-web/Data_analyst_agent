"""Specialised analytical agents.

Each agent wraps deterministic services; agents never fabricate results — every output
is produced by executed code, and the Validation agent independently re-checks outputs.
"""
import math
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..services import automl, cleaning, eda, explain, ingestion, insights, predictive
from ..services import statistics as stats_svc
from ..utils import datetime_cols, fmt, jsonable


@dataclass
class AgentResult:
    agent: str
    status: str  # succeeded | skipped | failed
    summary: str
    output: dict = field(default_factory=dict)
    checks: list[dict] = field(default_factory=list)

    def dict(self):
        return jsonable(self.__dict__)


class Agent:
    name = "agent"
    role = ""

    def run(self, ctx: dict) -> AgentResult:  # pragma: no cover - interface
        raise NotImplementedError


class DataUnderstandingAgent(Agent):
    name, role = "Data Understanding", "Inspects datasets and identifies structure"

    def run(self, ctx):
        df = ctx["df"]
        sch = ingestion.schema(df)
        types = {}
        for c in sch:
            types.setdefault(c["semantic_type"], []).append(c["name"])
        tgt = ctx.get("target") or automl.suggest_target(df)["suggested"]
        dts = datetime_cols(df)
        metric = ctx.get("metric") or insights.pick_metric(df)
        ctx.update(schema=sch, target=tgt, date_col=dts[0] if dts else None, metric=metric)
        return AgentResult(self.name, "succeeded",
                           f"{len(df):,} rows × {df.shape[1]} columns. Types: "
                           + ", ".join(f"{len(v)} {k}" for k, v in types.items())
                           + (f". Likely target: '{tgt}'" if tgt else ". No obvious prediction target")
                           + (f"; time axis: '{dts[0]}'" if dts else "") + f"; primary metric: '{metric}'.",
                           {"types": types, "target": tgt, "date_column": dts[0] if dts else None, "metric": metric})


class DataCleaningAgent(Agent):
    name, role = "Data Cleaning", "Performs preprocessing and data quality operations"
    SAFE_OPS = {"drop_duplicates", "trim_whitespace", "standardize_case", "impute", "convert_type", "invalid_to_null",
                "map_values", "drop_column"}

    def run(self, ctx):
        df = ctx["df"]
        before = cleaning.assess(df)
        plan = [s for s in before["recommended_plan"] if s["op"] in self.SAFE_OPS
                and s.get("column") != ctx.get("target")]
        if not plan:
            return AgentResult(self.name, "succeeded", f"Quality score {before['score']}/100; no cleaning needed.",
                               {"before": before["score"], "plan": []})
        cleaned, log = cleaning.apply_plan(df, plan)
        after = cleaning.assess(cleaned)
        ctx["df"] = cleaned  # downstream agents use the cleaned working copy; original is untouched
        ctx["cleaning_plan"], ctx["cleaning_log"] = plan, log
        return AgentResult(self.name, "succeeded",
                           f"Quality {before['score']} → {after['score']} after {len(plan)} operation(s) on a working "
                           f"copy. The original dataset is unchanged; the cleaned version is saved pending your "
                           f"approval.", {"before": before["score"], "after": after["score"], "log": log,
                                          "comparison": cleaning.compare(before, after)})


class DataAnalystAgent(Agent):
    name, role = "Data Analyst", "Performs EDA, SQL and descriptive analysis"

    def run(self, ctx):
        r = eda.run(ctx["df"])
        ctx["eda"] = r
        top = [f["title"] for f in r["findings"][:3]]
        return AgentResult(self.name, "succeeded",
                           f"{len(r['findings'])} findings, {len(r['charts'])} charts. " + "; ".join(top), r)


class StatisticalAgent(Agent):
    name, role = "Statistical", "Handles statistical tests and inference"

    def run(self, ctx):
        df = ctx["df"]
        tests = []
        target = ctx.get("target")
        tried = set()
        candidates = []
        if target:
            imp = [p for p in ctx.get("eda", {}).get("top_pairs", []) if target in (p["a"], p["b"])]
            for p in imp[:2]:
                candidates.append([target, p["b"] if p["a"] == target else p["a"]])
            sem = ingestion.semantic_type(df[target])
            cats = [c["name"] for c in ctx.get("schema", []) if c["semantic_type"] in ("categorical", "binary")
                    and c["name"] != target and 2 <= c["unique"] <= 12]
            nums = [c["name"] for c in ctx.get("schema", []) if c["semantic_type"] == "numeric" and c["name"] != target]
            if sem in ("binary", "boolean", "categorical"):
                candidates += [[target, c] for c in cats[:2]]
                candidates += [[n, target] for n in nums[:2]]
            else:
                candidates += [[target, c] for c in cats[:2]]
        for p in ctx.get("eda", {}).get("top_pairs", [])[:1]:
            candidates.append([p["a"], p["b"]])
        for vars_ in candidates:
            key = tuple(sorted(vars_))
            if key in tried:
                continue
            tried.add(key)
            recs = stats_svc.recommend(df, vars_)
            if not recs:
                continue
            rec = recs[0]
            try:
                res = stats_svc.run(df, rec["test"], rec["params"])
                res.pop("chart", None)
                tests.append({"test": rec["test"], "params": rec["params"], "why": rec["why"], "result": res})
            except Exception as e:  # noqa: BLE001
                tests.append({"test": rec["test"], "params": rec["params"], "error": str(e)})
            if len(tests) >= 4:
                break
        ctx["tests"] = tests
        ok = [t for t in tests if "result" in t]
        sig = [t for t in ok if t["result"].get("significant")]
        return AgentResult(self.name, "succeeded" if tests else "skipped",
                           f"Ran {len(ok)} test(s); {len(sig)} significant. "
                           + " ".join(t["result"]["interpretation"] for t in sig[:2]), {"tests": tests})


class MachineLearningAgent(Agent):
    name, role = "Machine Learning", "Handles model selection, training and evaluation"

    def run(self, ctx):
        df = ctx["df"]
        target = ctx.get("target")
        task = "clustering" if ctx.get("objective_kind") == "segmentation" or not target else None
        if task == "clustering" and len([c for c in ctx.get("schema", []) if c["semantic_type"] == "numeric"]) < 2:
            return AgentResult(self.name, "skipped", "Not enough numeric variables for clustering.")
        r = automl.train(df, None if task == "clustering" else target, task=task, tune=ctx.get("tune", True),
                         progress=ctx.get("progress_cb", lambda *a: None))
        ctx["model_result"] = r
        return AgentResult(self.name, "succeeded", r["documentation"],
                           {k: v for k, v in r.items() if k not in ("baseline", "test_predictions")})


class PredictiveAgent(Agent):
    name, role = "Predictive", "Performs forecasting and prediction"

    def run(self, ctx):
        df, date, metric = ctx["df"], ctx.get("date_col"), ctx.get("metric")
        if not (date and metric):
            return AgentResult(self.name, "skipped", "No time axis and metric available for forecasting.")
        try:
            r = predictive.forecast(df, date, metric, horizon=ctx.get("horizon", 6))
        except ValueError as e:
            return AgentResult(self.name, "skipped", f"Forecast not possible: {e}")
        ctx["forecast"] = r
        return AgentResult(self.name, "succeeded", r["summary"], r)


class ExplainabilityAgent(Agent):
    name, role = "Explainability", "Explains model decisions using XAI"

    def run(self, ctx):
        mr = ctx.get("model_result")
        if not mr or mr["task"] == "clustering":
            if mr and mr.get("cluster_descriptions"):
                desc = "; ".join(f"Cluster {d['cluster']} ({100 * d['share']:.0f}%): {', '.join(d['traits']) or 'average'}"
                                 for d in mr["cluster_descriptions"])
                return AgentResult(self.name, "succeeded", desc, {"clusters": mr["cluster_descriptions"]})
            return AgentResult(self.name, "skipped", "No supervised model to explain.")
        bundle = automl.load(mr["path"])
        r = explain.global_explanation(bundle, ctx["df"], n=300)
        ctx["explanation"] = r
        return AgentResult(self.name, "succeeded", r["summary"], r)


class InsightsAgent(Agent):
    name, role = "Insights", "Identifies patterns and generates recommendations"

    def run(self, ctx):
        r = insights.run(ctx["df"], metric=ctx.get("metric"), date_col=ctx.get("date_col"))
        ctx["insights"] = r
        return AgentResult(self.name, "succeeded",
                           f"{len(r['insights'])} insights and {len(r['recommendations'])} evidence-backed "
                           f"recommendations for {r['metric']}.", r)


class ValidationAgent(Agent):
    name, role = "Validation", "Verifies calculations, results and analytical assumptions"

    def run(self, ctx):
        checks: list[dict] = []
        df = ctx["df"]

        def check(name, passed, detail, severity="error"):
            checks.append({"check": name, "passed": bool(passed), "detail": detail,
                           "severity": "info" if passed else severity})

        e = ctx.get("eda")
        if e:
            check("EDA row count", e["overview"]["rows"] == len(df), f"reported {e['overview']['rows']}, actual {len(df)}")
            for s in e["numeric"][:5]:
                actual = float(pd.to_numeric(df[s["column"]], errors="coerce").mean())
                check(f"Mean of {s['column']} recomputed", math.isclose(actual, s["mean"], rel_tol=1e-6, abs_tol=1e-9),
                      f"reported {fmt(s['mean'])}, recomputed {fmt(actual)}")
            if e.get("correlation"):
                m = np.array(e["correlation"]["matrix"], dtype=float)
                check("Correlations within [-1, 1]", np.nanmax(np.abs(m)) <= 1 + 1e-9, "matrix bounds")
        for t in ctx.get("tests", []):
            r = t.get("result")
            if not r:
                continue
            p = r.get("p_value")
            if p is not None:
                check(f"{r['test']}: valid p-value", 0 <= p <= 1, f"p = {p}")
            failed = [a["name"] for a in r.get("assumptions", []) if a.get("passed") is False]
            if failed:
                check(f"{r['test']}: assumptions", False, "Violated: " + ", ".join(failed), "warning")
        mr = ctx.get("model_result")
        if mr:
            m = mr["metrics"]
            if mr["task"] == "classification":
                check("Model beats majority-class baseline", m["accuracy"] > m["baseline_accuracy"],
                      f"accuracy {m['accuracy']:.3f} vs baseline {m['baseline_accuracy']:.3f}", "warning")
                if m.get("roc_auc") is not None:
                    check("ROC-AUC not suspiciously perfect (leakage)", m["roc_auc"] < 0.995,
                          f"AUC {m['roc_auc']:.4f}", "warning")
                for k in ("accuracy", "precision", "recall", "f1"):
                    check(f"{k} within [0, 1]", 0 <= m[k] <= 1, f"{k} = {m[k]:.4f}")
            elif mr["task"] == "regression":
                check("Model beats mean baseline", m["rmse"] < m["baseline_rmse"],
                      f"RMSE {fmt(m['rmse'])} vs baseline {fmt(m['baseline_rmse'])}", "warning")
                check("R² not suspiciously perfect (leakage)", m["r2"] < 0.995, f"R² {m['r2']:.4f}", "warning")
                check("RMSE ≥ MAE (consistency)", m["rmse"] + 1e-9 >= m["mae"], f"RMSE {fmt(m['rmse'])}, MAE {fmt(m['mae'])}")
            else:
                check("Silhouette within [-1, 1]", -1 <= m["silhouette"] <= 1, f"{m['silhouette']:.3f}")
                check("Cluster structure is meaningful", m["silhouette"] >= 0.2, f"silhouette {m['silhouette']:.3f}",
                      "warning")
            lb = [r for r in mr.get("leaderboard", []) if r.get("cv_score") is not None and r.get("test_score") is not None]
            for r in lb[:1]:
                gap = r["test_score"] - (r.get("tuned_cv_score") or r["cv_score"])
                check("Holdout consistent with cross-validation", abs(gap) < 0.15 * max(abs(r["cv_score"]), 1e-9) + 0.05,
                      f"CV {fmt(r['cv_score'])} vs holdout {fmt(r['test_score'])}", "warning")
            if mr.get("excluded_features"):
                leaks = [x for x in mr["excluded_features"] if "leakage" in x["reason"]]
                if leaks:
                    check("Leakage guard", True, "Excluded: " + ", ".join(x["column"] for x in leaks))
        fc = ctx.get("forecast")
        if fc:
            check("Forecast beats naive baseline", (fc.get("skill_vs_naive") or 0) > 0,
                  f"skill {fmt(fc.get('skill_vs_naive'))}", "warning")
            check("Forecast intervals ordered", all(f["lower"] <= f["prediction"] <= f["upper"] for f in fc["forecast"]),
                  "lower ≤ prediction ≤ upper")
        ins = ctx.get("insights")
        if ins:
            ids = {i["id"] for i in ins["insights"]}
            check("Every recommendation cites evidence", all(set(r["evidence"]) <= ids and r["evidence"]
                                                             for r in ins["recommendations"]),
                  f"{len(ins['recommendations'])} recommendations")
        ctx["validation"] = checks
        errors = [c for c in checks if not c["passed"] and c["severity"] == "error"]
        warns = [c for c in checks if not c["passed"] and c["severity"] == "warning"]
        return AgentResult(self.name, "failed" if errors else "succeeded",
                           f"{len(checks)} checks: {len(checks) - len(errors) - len(warns)} passed, {len(warns)} "
                           f"warnings, {len(errors)} errors.", {"checks": checks}, checks)


class ReportingAgent(Agent):
    name, role = "Reporting", "Produces comprehensive analytical reports"

    def run(self, ctx):
        # Report assembly needs persisted analyses; the orchestrator supplies a builder callback.
        builder = ctx.get("report_builder")
        if not builder:
            return AgentResult(self.name, "skipped", "No report builder available.")
        rep = builder(ctx)
        return AgentResult(self.name, "succeeded", f"Report #{rep['id']} generated with {rep['sections']} sections.",
                           rep)


OBJECTIVE_PATTERNS = [
    ("segmentation", r"segment|cluster|group (my|the) customers|personas"),
    ("forecast", r"forecast|predict (future|next)|projection|demand|next (month|quarter|year)"),
    ("prediction", r"predict|classif|churn|risk|propensity|likelihood|score"),
    ("root_cause", r"why|root cause|decline|drop|decrease|increase|change"),
]


def classify_objective(objective: str) -> str:
    o = (objective or "").lower()
    for k, p in OBJECTIVE_PATTERNS:
        if re.search(p, o):
            return k
    return "full"


ALL_AGENTS = [DataUnderstandingAgent(), DataCleaningAgent(), DataAnalystAgent(), StatisticalAgent(),
              MachineLearningAgent(), PredictiveAgent(), ExplainabilityAgent(), InsightsAgent(), ValidationAgent(),
              ReportingAgent()]
