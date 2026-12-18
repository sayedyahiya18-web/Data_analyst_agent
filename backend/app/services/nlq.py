"""Natural-language data analyst.

Pipeline: question → plan (LLM, or deterministic intent parser when no LLM is configured)
→ generated Python/SQL (or a built-in analysis tool) → sandboxed execution with self-repair
→ narrative grounded in the actual result → validation that every cited number is traceable.
"""
import difflib
import json
import re

import numpy as np
import pandas as pd

from ..utils import categorical_cols, datetime_cols, df_records, fmt, jsonable, numeric_cols
from . import charts, insights, predictive, sandbox
from . import statistics as stats_svc
from .ingestion import semantic_type
from .llm import LLM, LLMUnavailable

MAX_REPAIRS = 2


# ====================================================================== context

def dataset_context(df: pd.DataFrame, name: str) -> str:
    lines = [f"Dataset '{name}': {len(df):,} rows × {df.shape[1]} columns. Columns:"]
    for c in df.columns:
        s = df[c]
        sem = semantic_type(s)
        desc = f"- {c!r} ({sem}, dtype {s.dtype}, {s.isna().mean() * 100:.0f}% missing"
        if sem == "numeric":
            desc += f", min {fmt(s.min())}, mean {fmt(s.mean())}, max {fmt(s.max())}"
        elif sem in ("categorical", "binary", "boolean"):
            desc += f", values: {[str(v) for v in s.dropna().value_counts().index[:8]]}"
        elif sem == "datetime":
            desc += f", from {s.min()} to {s.max()}"
        lines.append(desc + ")")
    return "\n".join(lines)


# ====================================================================== column matching

def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _stem(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


def match_columns(question: str, columns: list[str]) -> list[str]:
    """Find columns mentioned in the question, ordered by where they appear.

    A column matches when its full name appears, or when *every* meaningful token of the
    name appears (exactly or as a close spelling variant) — so "customer segments" does not
    match `customer_rating`.
    """
    q = _norm(question)
    words = q.split()
    offsets, o = [], 0
    for w in words:
        o = q.index(w, o)
        offsets.append(o)
        o += len(w)
    qwords = [_stem(w) for w in words]
    found = []
    for c in columns:
        cn = _norm(c)
        if not cn:
            continue
        ctoks = [_stem(t) for t in cn.split() if len(t) >= 2]
        pos = None
        m = re.search(rf"\b{re.escape(cn)}s?\b", q)
        if m:
            pos = m.start()
        elif ctoks:
            hits = []
            for t in ctoks:
                if t in qwords:
                    hits.append(qwords.index(t))
                elif len(t) >= 4:
                    close = difflib.get_close_matches(t, qwords, n=1, cutoff=0.86)
                    if close:
                        hits.append(qwords.index(close[0]))
            if len(hits) == len(ctoks):
                pos = offsets[min(hits)]
        if pos is not None:
            found.append((pos, -len(cn), c))
    found.sort()
    out = []
    for _, _, c in found:
        if c not in out:
            out.append(c)
    return out


# ====================================================================== deterministic planner

_INTENTS = [
    ("why", r"\bwhy\b|root cause|what caused|reason for|explain the (drop|decline|increase|change)"),
    ("anomaly", r"unusual|anomal|outlier|strange|weird|suspicious|fraud"),
    ("compare_years", r"compar\w*.*\b(19|20)\d{2}\b.*\b(19|20)\d{2}\b|year over year|\byoy\b|between (19|20)\d{2} and"),
    ("correlation", r"relationship|correlat|relate|associat|impact of|effect of|affect|depend"),
    ("forecast", r"forecast|predict (the )?(next|future)|projection|next (month|quarter|year|week)"),
    ("trend", r"trend|over time|monthly|weekly|daily|by month|by year|growth|evolution|seasonal"),
    ("segments", r"segment"),
    ("top", r"\b(top|highest|most|best|largest|biggest|leading|max(imum)?|greatest)\b"),
    ("bottom", r"\b(bottom|lowest|least|worst|smallest|min(imum)?|fewest)\b"),
    ("distribution", r"distribution|histogram|spread|range of"),
    ("aggregate", r"\b(average|mean|total|sum|median|count|how many|number of)\b"),
    ("summary", r"summar|describe|overview|tell me about|what('s| is) in|important|insight|key"),
]


def detect_intent(q: str) -> str:
    ql = q.lower()
    for name, pat in _INTENTS:
        if re.search(pat, ql):
            return name
    return "summary"


def _agg_word(q: str) -> str:
    ql = q.lower()
    if re.search(r"\b(average|mean|typical|per)\b", ql):
        return "mean"
    if "median" in ql:
        return "median"
    if re.search(r"\b(count|how many|number of)\b", ql):
        return "count"
    return "sum"


def plan_rule_based(question: str, df: pd.DataFrame, memory: dict) -> dict:
    cols = list(df.columns)
    matched = match_columns(question, cols)
    num = [c for c in numeric_cols(df) if semantic_type(df[c]) in ("numeric",)]
    cats = categorical_cols(df, 200)
    dts = datetime_cols(df)
    m_num = [c for c in matched if c in num]
    m_cat = [c for c in matched if c in cats]
    intent = detect_intent(question)
    # Follow-ups ("what about by region?") reuse the previous metric/dimension.
    follow_up = bool(re.match(r"^\s*(and|what about|how about|now|also|same|then|by)\b", question.lower()))
    metric = (m_num or ([memory.get("metric")] if memory.get("metric") in cols else []) or
              [insights.pick_metric(df)] or [None])[0]
    dim = (m_cat or ([memory.get("dimension")] if follow_up and memory.get("dimension") in cols else []) or
           [c for c in cats if 2 <= df[c].nunique() <= 50][:1] or [None])[0]
    if follow_up and memory.get("intent") and intent == "summary":
        intent = memory["intent"]
    date = dts[0] if dts else None
    nmatch = re.search(r"\b(?:top|bottom|first|last)\s+(\d+)\b|\b(\d+)\s+(?:best|worst|top|largest|highest|lowest)",
                       question.lower())
    n = int(next(g for g in nmatch.groups() if g)) if nmatch else (
        1 if re.search(r"\bwhich\b.*\b(the )?(highest|most|lowest|least|best|worst)\b", question.lower())
        and not re.search(r"\b(products|customers|regions|segments|categories|items)\b", question.lower()) else 10)
    agg = _agg_word(question)
    plan = {"intent": intent, "metric": metric, "dimension": dim, "date": date, "n": n, "agg": agg,
            "matched_columns": matched}

    R = repr
    if intent in ("top", "bottom"):
        if not dim or not metric:
            intent = plan["intent"] = "summary"
        else:
            asc = intent == "bottom"
            plan.update(language="python", approach=f"Group by {dim}, compute {agg} of {metric}, rank "
                                                    f"{'ascending' if asc else 'descending'} and keep the top {n}.",
                        code=(f"g = df.groupby({R(dim)}, observed=True)[{R(metric)}].agg({R(agg)})\n"
                              f"share = g / g.sum() if {R(agg)} in ('sum', 'count') and g.sum() else None\n"
                              f"result = g.sort_values(ascending={asc}).head({max(n, 1)}).rename({R(f'{agg}_{metric}')}).reset_index()\n"
                              f"if share is not None:\n"
                              f"    result['share_pct'] = (result[{R(dim)}].map(share) * 100).round(2)\n"
                              f"import plotly.express as px\n"
                              f"figure = px.bar(g.sort_values(ascending={asc}).head(max({n}, 10)).reset_index(), "
                              f"x={R(dim)}, y={R(metric)})\n"))
            return plan
    if intent == "compare_years":
        years = sorted({int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", question)})
        if date and metric:
            yr_filter = f"d = d[d['year'].isin({years})]\n" if len(years) >= 2 else ""
            by = f"[{R(dim)}, 'year']" if dim and m_cat else "'year'"
            plan.update(language="python",
                        approach=f"Extract the year from {date}, aggregate {agg} of {metric} per year"
                                 + (f" and {dim}" if dim and m_cat else "") + ", and compute the change.",
                        code=(f"d = df.assign(year=pd.to_datetime(df[{R(date)}]).dt.year)\n{yr_filter}"
                              f"t = d.groupby({by}, observed=True)[{R(metric)}].agg({R(agg)})\n"
                              + (f"result = t.unstack('year')\n" if dim and m_cat else "result = t.to_frame()\n")
                              + (f"cols = list(result.columns)\n"
                                 f"if len(cols) >= 2:\n"
                                 f"    result['change'] = result[cols[-1]] - result[cols[0]]\n"
                                 f"    result['pct_change'] = (result['change'] / result[cols[0]].abs() * 100).round(2)\n"
                                 if dim and m_cat else
                                 f"result['change'] = result[{R(metric)}].diff()\n"
                                 f"result['pct_change'] = (result[{R(metric)}].pct_change() * 100).round(2)\n")
                              + "result = result.reset_index()\n"
                              + "import plotly.express as px\n"
                              + (f"figure = px.bar(t.reset_index(), x={R(dim)}, y={R(metric)}, color=t.reset_index()['year'].astype(str), barmode='group')\n"
                                 if dim and m_cat else f"figure = px.bar(t.reset_index(), x='year', y={R(metric)})\n")))
            return plan
        intent = plan["intent"] = "summary"
    if intent == "trend":
        if date and metric:
            span = (df[date].max() - df[date].min()).days
            freq = "MS" if span > 120 else "W" if span > 28 else "D"
            plan.update(language="python",
                        approach=f"Resample {metric} by {'month' if freq == 'MS' else 'week' if freq == 'W' else 'day'} "
                                 f"({agg}) and measure the trend with a linear fit.",
                        code=(f"s = df.set_index({R(date)})[{R(metric)}].resample({R(freq)}).{agg}()\n"
                              f"x = np.arange(len(s))\n"
                              f"slope = float(np.polyfit(x, s.fillna(s.mean()).values, 1)[0]) if len(s) > 1 else 0.0\n"
                              f"result = s.rename({R(metric)}).reset_index()\n"
                              f"result['pct_change'] = (result[{R(metric)}].pct_change() * 100).round(2)\n"
                              f"print('slope_per_period', slope)\n"
                              f"import plotly.express as px\n"
                              f"figure = px.line(result, x={R(date)}, y={R(metric)}, markers=True)\n"))
            return plan
        intent = plan["intent"] = "summary"
    if intent == "aggregate" and metric:
        by = dim if m_cat else None
        if by:
            code = (f"result = df.groupby({R(by)}, observed=True)[{R(metric)}].agg(['{agg}', 'count'])"
                    f".sort_values('{agg}', ascending=False).reset_index()\n"
                    f"import plotly.express as px\nfigure = px.bar(result.head(25), x={R(by)}, y='{agg}')\n")
        elif agg == "count" and not m_num:
            code = "result = pd.DataFrame({'rows': [len(df)], 'columns': [df.shape[1]]})\n"
        else:
            code = (f"s = pd.to_numeric(df[{R(metric)}], errors='coerce')\n"
                    f"result = pd.DataFrame({{'statistic': ['{agg}', 'count', 'missing'], "
                    f"'value': [s.{agg}(), s.count(), int(s.isna().sum())]}})\n")
        plan.update(language="python", approach=f"Compute the {agg} of {metric}" + (f" by {by}." if by else "."),
                    code=code)
        return plan
    if intent == "distribution":
        col = (m_num or m_cat or [metric])[0]
        if col:
            plan.update(language="python", approach=f"Summarise the distribution of {col}.",
                        code=(f"s = df[{R(col)}]\n"
                              + (f"result = s.describe(percentiles=[.05,.25,.5,.75,.95]).to_frame('value').reset_index()\n"
                                 f"import plotly.express as px\nfigure = px.histogram(df, x={R(col)}, nbins=40)\n"
                                 if col in num else
                                 f"result = s.value_counts().rename('count').reset_index()\n"
                                 f"import plotly.express as px\nfigure = px.bar(result.head(25), x={R(col)}, y='count')\n")))
            plan["metric"] = col
            return plan
    if intent == "segments":
        seg_dims = m_cat or [c for c in cats if 2 <= df[c].nunique() <= 30][:3]
        if seg_dims and metric:
            plan.update(language="python", dimension=seg_dims[0],
                        approach=f"Rank segments ({', '.join(seg_dims)}) by total and average {metric}.",
                        code=(f"result = df.groupby({R(seg_dims)}, observed=True)[{R(metric)}]"
                              f".agg(total='sum', average='mean', records='count')"
                              f".sort_values('total', ascending=False).head(15).reset_index()\n"
                              f"result['share_pct'] = (result['total'] / df[{R(metric)}].sum() * 100).round(2)\n"
                              f"import plotly.express as px\n"
                              f"figure = px.bar(result, x={R(seg_dims[0])}, y='total'"
                              + (f", color={R(seg_dims[1])}" if len(seg_dims) > 1 else "") + ")\n"))
            return plan
    if intent == "correlation":
        pair = m_num[:2]
        if len(pair) == 2:
            plan.update(language="tool", tool="correlation", args={"x": pair[0], "y": pair[1]},
                        approach=f"Pearson and Spearman correlation between {pair[0]} and {pair[1]} with a "
                                 f"confidence interval and assumption checks.")
            return plan
        if len(pair) == 1 and m_cat:
            plan.update(language="tool", tool="group_test", args={"value": pair[0], "group": m_cat[0]},
                        approach=f"Test whether {pair[0]} differs across {m_cat[0]}.")
            return plan
        if metric:
            plan.update(language="python", approach=f"Correlate every numeric variable with {metric}.",
                        code=(f"num = df.select_dtypes('number')\n"
                              f"result = num.corr(method='spearman')[{R(metric)}].drop({R(metric)})"
                              f".sort_values(key=abs, ascending=False).rename('spearman_rho').reset_index()\n"
                              f"import plotly.express as px\nfigure = px.bar(result, x='index', y='spearman_rho')\n"))
            return plan
    if intent == "anomaly":
        plan.update(language="tool", tool="anomalies", args={"columns": m_num or None},
                    approach="Isolation Forest over numeric variables, with the variables driving each flag.")
        return plan
    if intent == "why":
        plan.update(language="tool", tool="insights", args={"metric": metric, "dimensions": m_cat or None},
                    approach=f"Root-cause analysis: compare the latest period of {metric} with the previous one and "
                             f"decompose the change by segment; check associated drivers.")
        return plan
    if intent == "forecast" and date and metric:
        plan.update(language="tool", tool="forecast", args={"date_col": date, "value_col": metric, "horizon": 6},
                    approach=f"Backtested time-series forecast of {metric}.")
        return plan
    plan.update(language="tool", tool="insights", args={"metric": metric}, intent="summary",
                approach="Automated scan for changes, leading segments and drivers in the main metric.")
    return plan


# ====================================================================== LLM planner

SYSTEM_PLANNER = """You are an expert data analyst. You answer questions about a pandas DataFrame `df` by writing code.
Rules:
- Respond ONLY with JSON: {"approach": str, "language": "python"|"sql"|"tool", "code": str, "tool": str|null, "args": object|null}
- python: pandas as pd and numpy as np are available. Assign the final answer to `result` (prefer a small DataFrame,
  max ~50 rows). Optionally create a Plotly figure in `figure` (import plotly.express as px). Never read or write files,
  never use the network, never import modules other than pandas, numpy, scipy, statsmodels, sklearn, plotly, math,
  statistics, datetime, collections, itertools, re, json.
- sql: one SQLite SELECT over table `data`.
- tool: use built-in validated analyses when they fit: "insights" (args: metric, dimensions) for why/root-cause questions,
  "anomalies" (args: columns) for unusual patterns, "correlation" (args: x, y), "group_test" (args: value, group),
  "forecast" (args: date_col, value_col, horizon).
- Use exact column names. Handle missing values. Do not invent columns."""

SYSTEM_NARRATOR = """You are an expert data analyst explaining results to a business user.
Use ONLY numbers that appear in the provided result. Never invent figures. If the result cannot answer the question,
say so. Distinguish correlation from causation. Respond as JSON: {"answer": markdown string (2-6 sentences, lead with
the direct answer), "follow_ups": [up to 3 short follow-up questions]}."""


def plan_llm(llm: LLM, question: str, ctx: str, history: list[dict]) -> dict:
    msgs = [{"role": "system", "content": SYSTEM_PLANNER + "\n\n" + ctx}]
    for h in history[-6:]:
        msgs.append({"role": h["role"], "content": h["content"][:1500]})
    msgs.append({"role": "user", "content": question})
    return llm.chat_json(msgs)


def repair_llm(llm: LLM, question: str, ctx: str, plan: dict, error: str) -> dict:
    msgs = [{"role": "system", "content": SYSTEM_PLANNER + "\n\n" + ctx},
            {"role": "user", "content": question},
            {"role": "assistant", "content": json.dumps(plan)},
            {"role": "user", "content": f"Execution failed with: {error}\nFix the code and respond with the same JSON."}]
    return llm.chat_json(msgs)


# ====================================================================== execution

def execute(plan: dict, df: pd.DataFrame) -> dict:
    lang = plan.get("language")
    if lang == "python":
        out = sandbox.run_python(plan["code"], df)
        if not out["status"]["ok"]:
            raise sandbox.SandboxError(out["status"]["error"])
        return out
    if lang == "sql":
        return sandbox.run_sql(plan["code"], df)
    if lang == "tool":
        return run_tool(plan.get("tool"), plan.get("args") or {}, df)
    raise sandbox.SandboxError(f"Unknown plan language '{lang}'")


def run_tool(tool: str, args: dict, df: pd.DataFrame) -> dict:
    args = {k: v for k, v in args.items() if v is not None}
    if tool == "insights":
        r = insights.run(df, **{k: v for k, v in args.items() if k in ("metric", "date_col", "dimensions")})
        rows = [[i["severity"], i["title"], i["explanation"]] for i in r["insights"]]
        return {"status": {"ok": True}, "tool_result": r,
                "result": {"kind": "table", "columns": ["severity", "insight", "evidence"], "rows": rows,
                           "total_rows": len(rows)},
                "figure": r["charts"][0]["figure"] if r["charts"] else None}
    if tool == "anomalies":
        r = predictive.anomaly_scores(df, args.get("columns"))
        top = r["top"]
        cols = list(top[0].keys()) if top else []
        cols = [c for c in cols if c not in ("is_anomaly",)]
        return {"status": {"ok": True}, "tool_result": {"summary": r["summary"], "n_anomalies": r["n_anomalies"]},
                "result": {"kind": "table", "columns": cols, "rows": [[t[c] for c in cols] for t in top[:25]],
                           "total_rows": r["n_anomalies"]}, "figure": r["chart"]}
    if tool == "correlation":
        r = stats_svc.run(df, "correlation", args)
        return {"status": {"ok": True}, "tool_result": r, "figure": r.get("chart"),
                "result": {"kind": "dict", "value": {k: r[k] for k in ("statistic", "p_value", "ci", "n", "spearman")}}}
    if tool == "group_test":
        rec = stats_svc.recommend(df, [args["value"], args["group"]])
        test = next((x["test"] for x in rec if x["test"] in ("two_sample_t", "mann_whitney", "anova", "kruskal")),
                    "kruskal")
        r = stats_svc.run(df, test, {"value": args["value"], "group": args["group"]})
        return {"status": {"ok": True}, "tool_result": r, "figure": r.get("chart"),
                "result": {"kind": "dict", "value": {"test": r["test"], "statistic": r["statistic"],
                                                     "p_value": r["p_value"], "groups": r.get("groups"),
                                                     "effect_size": r.get("effect_size")}}}
    if tool == "forecast":
        r = predictive.forecast(df, args["date_col"], args["value_col"], int(args.get("horizon", 6)))
        rows = [[f["date"], f["prediction"], f["lower"], f["upper"]] for f in r["forecast"]]
        return {"status": {"ok": True}, "tool_result": {"summary": r["summary"], "model": r["model"]},
                "figure": r["chart"], "result": {"kind": "table", "columns": ["date", "forecast", "lower", "upper"],
                                                 "rows": rows, "total_rows": len(rows)}}
    raise sandbox.SandboxError(f"Unknown tool '{tool}'")


# ====================================================================== narration (deterministic)

def narrate_rule_based(plan: dict, out: dict, question: str) -> tuple[str, list[str]]:
    res = out.get("result") or {}
    intent, metric, dim = plan["intent"], plan.get("metric"), plan.get("dimension")
    tr = out.get("tool_result") or {}
    follow = []
    if plan.get("language") == "tool":
        if plan["tool"] == "insights":
            ins = tr.get("insights", [])
            if not ins:
                return f"No notable changes or patterns were detected in {tr.get('metric', metric)}.", []
            text = ""
            change = next((i for i in ins if i["type"] == "change"), None)
            if change and change["evidence"].get("pct_change") is not None:
                pct = change["evidence"]["pct_change"]
                ql = question.lower()
                if (pct > 0 and re.search(r"decreas|declin|drop|fall|fell|down", ql)) or \
                        (pct < 0 and re.search(r"increas|grow|rise|rose|up\b", ql)):
                    text = (f"Note: the data does not support the premise — in the latest period "
                            f"{tr.get('metric')} actually {'rose' if pct > 0 else 'fell'}. ")
            text += " ".join(f"**{i['title']}.** {i['explanation']}" for i in ins[:3])
            if tr.get("recommendations"):
                text += "\n\n**Suggested next step:** " + tr["recommendations"][0]["text"]
            return text, [f"Show {tr.get('metric')} trend over time", "Find unusual patterns in this dataset"]
        if plan["tool"] in ("anomalies", "forecast"):
            return tr["summary"], ["Why did these occur?"] if plan["tool"] == "anomalies" else []
        if plan["tool"] in ("correlation", "group_test"):
            return tr["interpretation"], []
    rows, cols = res.get("rows") or [], res.get("columns") or []
    if res.get("kind") != "table" or not rows:
        return "The analysis ran but returned no rows for this question.", []
    if intent in ("top", "bottom"):
        first = rows[0]
        word = "highest" if intent == "top" else "lowest"
        text = f"**{first[0]}** has the {word} {plan['agg']} of {metric}: **{fmt(first[1])}**"
        if "share_pct" in cols:
            text += f" ({fmt(first[cols.index('share_pct')])}% of the total)"
        text += "."
        if len(rows) > 1:
            text += " Next: " + ", ".join(f"{r[0]} ({fmt(r[1])})" for r in rows[1:4]) + "."
        follow = [f"Show {metric} over time for {first[0]}", f"Why is {first[0]} {'leading' if intent == 'top' else 'lagging'}?"]
        return text, follow
    if intent == "compare_years":
        if "pct_change" in cols and len(rows) >= 1:
            if cols[0] == "year":
                last = rows[-1]
                return (f"{metric} ({plan['agg']}) was **{fmt(last[1])}** in {last[0]} vs **{fmt(rows[-2][1])}** in "
                        f"{rows[-2][0]} ({fmt(last[cols.index('pct_change')])}% change).") if len(rows) >= 2 else \
                    f"Only one year of data is available: {fmt(rows[0][1])} in {rows[0][0]}.", []
            ranked = sorted(rows, key=lambda r: (r[cols.index("change")] if r[cols.index("change")] is not None else 0))
            worst, best = ranked[0], ranked[-1]
            return (f"Biggest increase: **{best[0]}** ({fmt(best[cols.index('change')])}, "
                    f"{fmt(best[cols.index('pct_change')])}%). Biggest decrease: **{worst[0]}** "
                    f"({fmt(worst[cols.index('change')])}, {fmt(worst[cols.index('pct_change')])}%)."), []
    if intent == "trend":
        vals = [r[1] for r in rows if r[1] is not None]
        m = re.search(r"slope_per_period\s+(-?[\d.e+-]+)", out.get("stdout", ""))
        slope = float(m.group(1)) if m else None
        if len(vals) >= 2:
            peak = max(rows, key=lambda r: r[1] if r[1] is not None else -np.inf)
            return (f"{metric} went from **{fmt(vals[0])}** in the first period to **{fmt(vals[-1])}** in the latest "
                    f"({len(vals)} periods). The linear trend is **{'upward' if (slope or 0) > 0 else 'downward'}** "
                    f"({fmt(slope)} per period). Peak: {fmt(peak[1])} at {str(peak[0])[:10]}."), \
                [f"Why did {metric} change in the latest period?", f"Forecast {metric} for the next 6 periods"]
    if intent == "segments":
        top = rows[0]
        return (f"The top segment is **{' / '.join(str(v) for v in top[:len(cols) - 4])}** with total {metric} "
                f"**{fmt(top[cols.index('total')])}** ({fmt(top[cols.index('share_pct')])}% of all {metric}) and an "
                f"average of {fmt(top[cols.index('average')])} per record."), []
    if intent == "distribution":
        if cols[:2] == ["index", "value"]:
            st = {r[0]: r[1] for r in rows}
            return (f"{metric}: mean **{fmt(st.get('mean'))}**, median **{fmt(st.get('50%'))}**, standard deviation "
                    f"{fmt(st.get('std'))}. 90% of values lie between {fmt(st.get('5%'))} and {fmt(st.get('95%'))} "
                    f"(full range {fmt(st.get('min'))} to {fmt(st.get('max'))})."), \
                [f"Are there outliers in {metric}?", f"What drives {metric}?"]
        top = rows[0]
        return (f"The most common {metric} is **{top[0]}** ({fmt(top[1])} records); {len(rows)} distinct values "
                f"in total."), []
    if intent == "aggregate":
        if cols[:2] == ["statistic", "value"]:
            return f"The {rows[0][0]} of {metric} is **{fmt(rows[0][1])}** (based on {fmt(rows[1][1])} values, " \
                   f"{fmt(rows[2][1])} missing).", []
        return f"Highest {plan['agg']} of {metric}: **{rows[0][0]}** ({fmt(rows[0][1])}).", []
    return f"Result computed over {res.get('total_rows', len(rows))} rows — see the table below.", []


# ====================================================================== validation

_NUM = re.compile(r"(?<![\w.])-?\d[\d,]*\.?\d*(?:e[+-]?\d+)?%?(?:[KMB]\b)?")


def _collect_numbers(obj, acc: list[float]):
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        acc.append(float(obj))
    elif isinstance(obj, str):
        for m in _NUM.findall(obj):
            v = _parse_num(m)
            if v is not None:
                acc.append(v)
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_numbers(v, acc)


def _parse_num(tok: str) -> float | None:
    mult = 1.0
    t = tok.rstrip("%")
    if t and t[-1] in "KMB":
        mult = {"K": 1e3, "M": 1e6, "B": 1e9}[t[-1]]
        t = t[:-1]
    try:
        return float(t.replace(",", "")) * mult
    except ValueError:
        return None


def verify_numbers(text: str, evidence) -> dict:
    """Check every number cited in the narrative against numbers present in the computed evidence."""
    known: list[float] = []
    _collect_numbers(evidence, known)
    arr = np.array(known) if known else np.array([0.0])
    cited, unverified = [], []
    for tok in _NUM.findall(text):
        v = _parse_num(tok)
        if v is None or (float(v).is_integer() and (abs(v) <= 12 or 1900 <= v <= 2100)):
            continue
        cited.append(tok)
        cands = [v, v / 100] if tok.endswith("%") else [v]
        ok = any(np.any(np.isclose(arr, c, rtol=0.01, atol=0.006 * max(1, abs(c)) if abs(c) < 1 else 0.5)) or
                 np.any(np.isclose(arr * 100, c, rtol=0.01)) or np.any(np.isclose(-arr, c, rtol=0.01))
                 for c in cands)
        if not ok:
            unverified.append(tok)
    return {"numbers_cited": len(cited), "unverified": unverified, "passed": not unverified}


# ====================================================================== entry point

def answer(question: str, df: pd.DataFrame, dataset_name: str, llm: LLM, history: list[dict], memory: dict) -> dict:
    log = []
    plan = None
    used_llm = False
    ctx = dataset_context(df, dataset_name)
    if llm.available:
        try:
            plan = plan_llm(llm, question, ctx, history)
            plan.setdefault("intent", "llm")
            used_llm = True
            log.append({"step": "plan", "by": llm.label, "approach": plan.get("approach")})
        except (LLMUnavailable, json.JSONDecodeError, KeyError) as e:
            log.append({"step": "plan", "error": f"LLM planning failed ({e}); using deterministic planner"})
    if plan is None:
        plan = plan_rule_based(question, df, memory)
        log.append({"step": "plan", "by": "deterministic planner", "intent": plan["intent"],
                    "approach": plan.get("approach")})

    out, attempts = None, 0
    while True:
        attempts += 1
        try:
            out = execute(plan, df)
            log.append({"step": "execute", "language": plan.get("language"), "ok": True,
                        "elapsed_s": out.get("elapsed_s")})
            break
        except (sandbox.SandboxError, ValueError, KeyError, RuntimeError) as e:
            log.append({"step": "execute", "language": plan.get("language"), "ok": False, "error": str(e)})
            if used_llm and attempts <= MAX_REPAIRS:
                try:
                    plan = repair_llm(llm, question, ctx, plan, str(e))
                    plan.setdefault("intent", "llm")
                    log.append({"step": "repair", "attempt": attempts, "approach": plan.get("approach")})
                    continue
                except (LLMUnavailable, json.JSONDecodeError):
                    pass
            if used_llm:
                # Fall back to the deterministic planner once before giving up.
                used_llm = False
                plan = plan_rule_based(question, df, memory)
                log.append({"step": "fallback", "by": "deterministic planner", "intent": plan["intent"]})
                continue
            return jsonable({"answer": f"I couldn't complete this analysis: {e}. Try rephrasing with exact column "
                                       f"names, e.g. one of: {', '.join(map(str, list(df.columns)[:8]))}.",
                             "plan": plan, "execution_log": log, "error": str(e), "follow_ups": [],
                             "validation": {"numbers_cited": 0, "unverified": [], "passed": True},
                             "memory": memory, "engine": "Deterministic planner"})

    evidence = {"result": out.get("result"), "stdout": out.get("stdout", ""), "tool": out.get("tool_result")}
    text, follow = None, []
    if used_llm:
        preview = json.dumps(jsonable(out.get("result")), default=str)[:6000]
        try:
            nar = llm.chat_json([{"role": "system", "content": SYSTEM_NARRATOR},
                                 {"role": "user", "content": f"Question: {question}\nApproach: {plan.get('approach')}\n"
                                                             f"Result: {preview}\nStdout: {out.get('stdout', '')[:1500]}"
                                                             + (f"\nTool summary: {json.dumps(jsonable(out.get('tool_result')), default=str)[:3000]}"
                                                                if out.get("tool_result") else "")}])
            text, follow = nar.get("answer"), nar.get("follow_ups", [])
        except (LLMUnavailable, json.JSONDecodeError):
            text = None
    if not text:
        text, follow = narrate_rule_based(plan, out, question)
    validation = verify_numbers(text, evidence)
    log.append({"step": "validate", **validation})
    if not validation["passed"]:
        text += ("\n\n> ⚠ Validation: the following figures could not be traced to the computed result and should "
                 f"be treated with caution: {', '.join(validation['unverified'])}.")
    fig = out.get("figure")
    if fig is None and plan.get("language") == "sql" and (out.get("result") or {}).get("rows"):
        fig = _auto_chart(out["result"])
    new_memory = {"metric": plan.get("metric") or memory.get("metric"),
                  "dimension": plan.get("dimension") or memory.get("dimension"),
                  "intent": plan.get("intent")}
    return jsonable({"answer": text, "plan": {k: v for k, v in plan.items() if k != "matched_columns"},
                     "code": plan.get("code") or (f"# built-in tool: {plan.get('tool')}({json.dumps(plan.get('args'))})"
                                                  if plan.get("language") == "tool" else None),
                     "language": plan.get("language"), "result": out.get("result"), "figure": fig,
                     "stdout": out.get("stdout"), "execution_log": log, "validation": validation,
                     "follow_ups": follow, "memory": new_memory, "engine": llm.label if used_llm else
                     "Deterministic planner"})


def _auto_chart(res: dict) -> dict | None:
    cols, rows = res["columns"], res["rows"]
    if len(cols) < 2 or len(rows) < 2:
        return None
    d = pd.DataFrame(rows, columns=cols)
    num = [c for c in cols if pd.api.types.is_numeric_dtype(d[c])]
    lab = [c for c in cols if c not in num]
    if num and lab:
        return charts.bar(d[lab[0]].astype(str).head(30).tolist(), d[num[0]].head(30).tolist(), "", lab[0], num[0])
    return None


def suggested_questions(df: pd.DataFrame) -> list[str]:
    metric = insights.pick_metric(df)
    cats = [c for c in categorical_cols(df) if 2 <= df[c].nunique() <= 50]
    dts = datetime_cols(df)
    num = [c for c in numeric_cols(df) if c != metric and semantic_type(df[c]) == "numeric"]
    qs = ["What are the most important insights in this dataset?"]
    if metric and cats:
        qs.append(f"Which {cats[0]} has the highest total {metric}?")
    if metric and dts:
        qs.append(f"Show the trend of {metric} over time")
        qs.append(f"Why did {metric} change in the latest period?")
    if metric and num:
        qs.append(f"What is the relationship between {num[0]} and {metric}?")
    qs.append("Find unusual patterns in this dataset")
    return qs[:6]
