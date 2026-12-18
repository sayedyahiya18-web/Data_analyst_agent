"""Report assembly and export (PDF, Excel, CSV, PowerPoint).

A report is assembled only from persisted, executed analyses — nothing is generated
without a backing computation. Sections with no underlying analysis are omitted and
listed under limitations.
"""
import csv
import io
import uuid
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from ..config import get_settings  # noqa: E402
from ..utils import fmt, jsonable  # noqa: E402
from . import charts, cleaning, eda  # noqa: E402

settings = get_settings()
NAVY, TEAL, GREY = "#1e3a5f", "#0f8b8d", "#8a9bb0"


def build(df: pd.DataFrame, dataset: dict, analyses: list[dict], models: list[dict], title: str | None = None,
          sections: list[str] | None = None) -> dict:
    want = set(sections or ["overview", "quality", "statistics", "eda", "correlations", "ml", "predictions",
                            "explanations", "insights", "recommendations", "limitations"])
    out: list[dict] = []
    limitations: list[str] = []
    discoveries: list[str] = []
    latest = {}
    for a in sorted(analyses, key=lambda a: a["created_at"]):
        latest.setdefault(a["kind"], []).append(a)

    # Overview — computed fresh from the data.
    quality = cleaning.assess(df)
    eda_res = latest.get("eda", [None])[-1]
    eda_r = eda_res["result"] if eda_res else eda.run(df, max_charts=4)
    if "overview" in want:
        ov = eda_r["overview"]
        out.append({"id": "overview", "title": "Dataset overview", "text":
                    f"{dataset['name']} (version {dataset['version']}) contains {ov['rows']:,} rows and "
                    f"{ov['columns']} columns: {ov['numeric']} numeric, {ov['categorical']} categorical and "
                    f"{ov['datetime']} date/time variables.",
                    "table": {"columns": ["Column", "Type", "Missing %", "Unique"],
                              "rows": [[c["name"], c["semantic_type"], c["missing_pct"], c["unique"]]
                                       for c in quality["schema"][:40]]}})
    if "quality" in want:
        iss = quality["issues"]
        out.append({"id": "quality", "title": "Data quality assessment",
                    "text": f"Quality score {quality['score']}/100 with {len(iss)} issue(s) detected. "
                            + " ".join(f"{i['column'] + ': ' if i['column'] else ''}{i['message']}" for i in iss[:6]),
                    "table": {"columns": ["Severity", "Type", "Column", "Detail"],
                              "rows": [[i["severity"], i["type"], i["column"] or "—", i["message"]] for i in iss[:25]]}})
        cl = latest.get("cleaning")
        if cl:
            c = cl[-1]["result"].get("comparison", {})
            if c:
                out[-1]["text"] += (f" A cleaning pass changed the quality score from {c.get('score_before')} to "
                                    f"{c.get('score_after')}.")
    if "eda" in want:
        f = eda_r["findings"]
        num = eda_r["numeric"][:10]
        sec = {"id": "eda", "title": "Exploratory analysis",
               "text": " ".join(f"{x['title']}. {x['explanation']}" for x in f[:6]) or "No notable patterns found.",
               "table": {"columns": ["Variable", "Mean", "Median", "Std", "Min", "Max", "Skew"],
                         "rows": [[s["column"], fmt(s["mean"]), fmt(s["median"]), fmt(s["std"]), fmt(s["min"]),
                                   fmt(s["max"]), fmt(s["skewness"])] for s in num]}}
        if num:
            sec["plot"] = {"type": "bar", "title": "Coefficient of variation by variable",
                           "labels": [s["column"] for s in num], "values": [abs(s["cv"] or 0) for s in num]}
        out.append(sec)
        discoveries += [x["title"] for x in f if x["severity"] == "high"][:4]
    if "correlations" in want and eda_r.get("correlation"):
        pairs = eda_r.get("top_pairs", [])[:8]
        out.append({"id": "correlations", "title": "Important correlations",
                    "text": "Strongest associations between numeric variables (correlation is not causation).",
                    "table": {"columns": ["Variable A", "Variable B", "Pearson r", "Spearman ρ", "p-value"],
                              "rows": [[p["a"], p["b"], round(p["pearson"], 3), round(p["spearman"], 3),
                                        f"{p['p_value']:.2g}"] for p in pairs]},
                    "plot": {"type": "heatmap", "title": "Correlation matrix", "labels": eda_r["correlation"]["columns"],
                             "matrix": eda_r["correlation"]["matrix"]}})
    if "statistics" in want:
        st = latest.get("stats", [])
        if st:
            out.append({"id": "statistics", "title": "Statistical findings",
                        "text": " ".join(a["result"].get("interpretation", "") for a in st[-6:]),
                        "table": {"columns": ["Test", "Statistic", "p-value", "Effect size", "Significant"],
                                  "rows": [[a["result"].get("test"), fmt(a["result"].get("statistic")),
                                            f"{a['result']['p_value']:.3g}" if a["result"].get("p_value") is not None
                                            else "—",
                                            (f"{a['result']['effect_size']['name']} = "
                                             f"{fmt(a['result']['effect_size']['value'])}")
                                            if a["result"].get("effect_size") else "—",
                                            {True: "yes", False: "no"}.get(a["result"].get("significant"), "—")]
                                           for a in st[-10:]]}})
        else:
            limitations.append("No hypothesis tests have been run for this dataset.")
    if "ml" in want:
        if models:
            m = models[-1]
            lb = m["leaderboard"]
            out.append({"id": "ml", "title": "Machine learning results",
                        "text": m["details"].get("documentation", ""),
                        "table": {"columns": ["Algorithm", "CV score", "Tuned CV", "Holdout"],
                                  "rows": [[r.get("algorithm"), fmt(r.get("cv_score") or r.get("silhouette")),
                                            fmt(r.get("tuned_cv_score")), fmt(r.get("test_score"))] for r in lb[:10]]},
                        "plot": {"type": "barh", "title": "Feature importance",
                                 "labels": [i["feature"] for i in m["details"].get("importance", [])[:12]],
                                 "values": [i["importance"] for i in m["details"].get("importance", [])[:12]]}
                        if m["details"].get("importance") else None})
            discoveries.append(f"Best model: {m['algorithm']} for {m['task']}"
                               + (f" of {m['target']}" if m["target"] else ""))
        else:
            limitations.append("No machine learning model has been trained on this dataset.")
    if "predictions" in want:
        fc = latest.get("forecast", [])
        if fc:
            r = fc[-1]["result"]
            out.append({"id": "predictions", "title": "Prediction & forecast analysis", "text": r["summary"],
                        "table": {"columns": ["Period", "Forecast", "Lower", "Upper"],
                                  "rows": [[f["date"], fmt(f["prediction"]), fmt(f["lower"]), fmt(f["upper"])]
                                           for f in r["forecast"][:24]]},
                        "plot": {"type": "forecast", "title": "Observed and forecast",
                                 "x": r["history"]["dates"][-60:], "y": r["history"]["values"][-60:],
                                 "fx": [f["date"] for f in r["forecast"]], "fy": [f["prediction"] for f in r["forecast"]],
                                 "lo": [f["lower"] for f in r["forecast"]], "hi": [f["upper"] for f in r["forecast"]]}})
        else:
            limitations.append("No forecast has been produced for this dataset.")
    if "explanations" in want:
        ex = latest.get("explain", [])
        if ex:
            r = ex[-1]["result"]
            out.append({"id": "explanations", "title": "Model explanations", "text": r.get("summary", ""),
                        "table": {"columns": ["Feature", "Mean |SHAP|"],
                                  "rows": [[i["feature"], fmt(i["mean_abs_shap"])] for i in r.get("importance", [])[:12]]}})
    recs = []
    if "insights" in want:
        ins = latest.get("insights", [])
        if ins:
            r = ins[-1]["result"]
            out.append({"id": "insights", "title": "Key discoveries & root cause",
                        "text": " ".join(f"{i['title']}. {i['explanation']}" for i in r["insights"][:6]),
                        "table": None})
            recs = r.get("recommendations", [])
            discoveries += [i["title"] for i in r["insights"] if i["severity"] == "high"][:4]
        else:
            limitations.append("The insights engine has not been run; recommendations are limited.")
    if "recommendations" in want and recs:
        out.append({"id": "recommendations", "title": "Recommendations",
                    "text": "Each recommendation is linked to the evidence that supports it.",
                    "table": {"columns": ["Priority", "Recommendation", "Evidence"],
                              "rows": [[r["priority"], r["text"], ", ".join(r["evidence"])] for r in recs]}})
    if "limitations" in want:
        limitations += ["Findings are based on observational data; associations do not imply causation.",
                        "Results reflect the dataset version analysed and may change with new data."]
        if quality["score"] < 80:
            limitations.append(f"Data quality score is {quality['score']}/100; some results may be affected.")
        out.append({"id": "limitations", "title": "Limitations & assumptions", "text": " ".join(limitations),
                    "table": None})
    summary = (f"This report analyses {dataset['name']} ({len(df):,} rows, {df.shape[1]} columns; data quality "
               f"{quality['score']}/100). ")
    if discoveries:
        summary += "Key discoveries: " + "; ".join(dict.fromkeys(discoveries)) + ". "
    if recs:
        summary += f"Top recommendation: {recs[0]['text']}"
    content = {"title": title or f"Analytical report — {dataset['name']}", "dataset": dataset,
               "generated_at": datetime.now(timezone.utc).isoformat(), "executive_summary": summary,
               "sections": [s for s in out if s]}
    # Interactive figures for the web view
    for s in content["sections"]:
        p = s.get("plot")
        if p:
            s["figure"] = _plotly(p)
    return jsonable(content)


def _plotly(p: dict) -> dict | None:
    t = p["type"]
    if t in ("bar", "barh"):
        return charts.bar(p["labels"], p["values"], "", "", "", horizontal=t == "barh")
    if t == "heatmap":
        return charts.heatmap(pd.DataFrame(p["matrix"], index=p["labels"], columns=p["labels"]), "")
    if t == "forecast":
        return charts.line(None, {"Observed": (p["x"], p["y"]), "Forecast": (p["fx"], p["fy"])}, "", "", "",
                           bands={"Interval": (p["fx"], p["lo"], p["hi"])}, dashed={"Forecast"})
    return None


# ---------------------------------------------------------------- static rendering

def _png(p: dict) -> bytes | None:
    fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=150)
    try:
        t = p["type"]
        if t == "bar":
            ax.bar([str(l)[:14] for l in p["labels"]], p["values"], color=NAVY)
            ax.tick_params(axis="x", rotation=35, labelsize=7)
        elif t == "barh":
            ax.barh([str(l)[:22] for l in p["labels"]][::-1], p["values"][::-1], color=NAVY)
            ax.tick_params(axis="y", labelsize=7)
        elif t == "heatmap":
            m = pd.DataFrame(p["matrix"]).values
            im = ax.imshow(m, cmap="RdBu", vmin=-1, vmax=1)
            ax.set_xticks(range(len(p["labels"])), [str(l)[:10] for l in p["labels"]], rotation=60, fontsize=6)
            ax.set_yticks(range(len(p["labels"])), [str(l)[:12] for l in p["labels"]], fontsize=6)
            fig.colorbar(im, ax=ax, shrink=0.8)
        elif t == "forecast":
            x = pd.to_datetime(p["x"])
            fx = pd.to_datetime(p["fx"])
            ax.plot(x, p["y"], color=NAVY, lw=1.6, label="Observed")
            ax.plot(fx, p["fy"], color=TEAL, lw=1.6, ls="--", label="Forecast")
            ax.fill_between(fx, p["lo"], p["hi"], color=TEAL, alpha=0.15, label="Interval")
            ax.legend(fontsize=7, frameon=False)
            ax.tick_params(labelsize=7)
        else:
            return None
        ax.set_title(p.get("title", ""), fontsize=9, loc="left", color="#334155")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        return buf.getvalue()
    finally:
        plt.close(fig)


def _out_path(ext: str) -> Path:
    return Path(settings.data_dir) / "reports" / f"{uuid.uuid4().hex}.{ext}"


def export_pdf(content: dict) -> str:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    path = _out_path("pdf")
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=colors.HexColor(NAVY), alignment=0, fontSize=20)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=colors.HexColor(NAVY), spaceBefore=12)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13.5, textColor=colors.HexColor("#1f2937"))
    cell = ParagraphStyle("c", parent=body, fontSize=7.5, leading=9.5)
    story = [Paragraph(_esc(content["title"]), h1),
             Paragraph(f"Generated {content['generated_at'][:16].replace('T', ' ')} UTC", body), Spacer(1, 10),
             Paragraph("Executive summary", h2), Paragraph(_esc(content["executive_summary"]), body), PageBreak()]
    for s in content["sections"]:
        story += [Paragraph(_esc(s["title"]), h2), Paragraph(_esc(s.get("text", "")), body), Spacer(1, 6)]
        if s.get("plot"):
            png = _png(s["plot"])
            if png:
                story += [Image(io.BytesIO(png), width=16 * cm, height=7.2 * cm), Spacer(1, 6)]
        t = s.get("table")
        if t and t.get("rows"):
            data = [[Paragraph(_esc(str(c)), cell) for c in t["columns"]]] + \
                   [[Paragraph(_esc(str(v)), cell) for v in r] for r in t["rows"][:30]]
            tbl = Table(data, repeatRows=1, hAlign="LEFT")
            tbl.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2f7")),
                                     ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#d4dbe5")),
                                     ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            story += [tbl, Spacer(1, 8)]
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                      bottomMargin=1.8 * cm, title=content["title"]).build(story)
    return str(path)


def _esc(s: str) -> str:
    return (s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("**", "")


def export_xlsx(content: dict, df: pd.DataFrame | None = None) -> str:
    path = _out_path("xlsx")
    with pd.ExcelWriter(path, engine="xlsxwriter") as xw:
        wb = xw.book
        wrap = wb.add_format({"text_wrap": True, "valign": "top"})
        bold = wb.add_format({"bold": True, "font_color": NAVY, "font_size": 14})
        ws = wb.add_worksheet("Summary")
        ws.set_column(0, 0, 110, wrap)
        ws.write(0, 0, content["title"], bold)
        ws.write(2, 0, content["executive_summary"])
        row = 4
        for s in content["sections"]:
            ws.write(row, 0, s["title"], wb.add_format({"bold": True}))
            ws.write(row + 1, 0, s.get("text", ""))
            row += 3
        for s in content["sections"]:
            t = s.get("table")
            if t and t.get("rows"):
                pd.DataFrame(t["rows"], columns=t["columns"]).to_excel(xw, sheet_name=s["title"][:31], index=False)
        if df is not None:
            df.head(100_000).to_excel(xw, sheet_name="Data", index=False)
    return str(path)


def export_csv(content: dict) -> str:
    path = _out_path("csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["section", "item", "detail"])
        w.writerow(["Executive summary", "", content["executive_summary"]])
        for s in content["sections"]:
            w.writerow([s["title"], "summary", s.get("text", "")])
            t = s.get("table")
            if t and t.get("rows"):
                for r in t["rows"]:
                    w.writerow([s["title"], r[0], " | ".join(f"{c}: {v}" for c, v in zip(t["columns"][1:], r[1:]))])
    return str(path)


def export_pptx(content: dict) -> str:
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.util import Inches, Pt

    path = _out_path("pptx")
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    navy = RGBColor(0x1E, 0x3A, 0x5F)

    def textbox(slide, text, top, size=14, bold=False, color=None, height=1.0):
        tb = slide.shapes.add_textbox(Inches(0.7), Inches(top), Inches(11.9), Inches(height))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = text
        p.font.size, p.font.bold = Pt(size), bold
        if color:
            p.font.color.rgb = color
        return tb

    s = prs.slides.add_slide(blank)
    textbox(s, content["title"], 2.4, 34, True, navy, 1.2)
    textbox(s, f"Generated {content['generated_at'][:10]}", 3.7, 14, color=RGBColor(0x64, 0x74, 0x8B))
    s = prs.slides.add_slide(blank)
    textbox(s, "Executive summary", 0.5, 26, True, navy)
    textbox(s, content["executive_summary"], 1.5, 16, height=5)
    for sec in content["sections"]:
        s = prs.slides.add_slide(blank)
        textbox(s, sec["title"], 0.5, 24, True, navy)
        txt = sec.get("text", "")
        png = _png(sec["plot"]) if sec.get("plot") else None
        textbox(s, txt[:900] + ("…" if len(txt) > 900 else ""), 1.3, 13, height=2.2 if png else 5.5)
        if png:
            s.shapes.add_picture(io.BytesIO(png), Inches(1.6), Inches(3.4), width=Inches(10))
        elif sec.get("table") and sec["table"].get("rows"):
            t = sec["table"]
            rows = t["rows"][:10]
            shape = s.shapes.add_table(len(rows) + 1, len(t["columns"]), Inches(0.7), Inches(3.3), Inches(11.9),
                                       Inches(0.3 * (len(rows) + 1)))
            for j, c in enumerate(t["columns"]):
                shape.table.cell(0, j).text = str(c)
            for i, r in enumerate(rows):
                for j, v in enumerate(r):
                    shape.table.cell(i + 1, j).text = str(v)[:80]
            for row in shape.table.rows:
                for c in row.cells:
                    for p in c.text_frame.paragraphs:
                        p.font.size = Pt(10)
    prs.save(path)
    return str(path)
