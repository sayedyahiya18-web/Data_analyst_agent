"""Correctness tests for the analytical services (independent of the API)."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from app.sample_data import customer_churn, retail_sales
from app.services import cleaning, eda, ingestion, nlq, sandbox
from app.services import statistics as st


@pytest.fixture(scope="module")
def churn():
    return ingestion.infer_types(customer_churn())[0]


@pytest.fixture(scope="module")
def sales():
    return ingestion.infer_types(retail_sales())[0]


def test_type_inference():
    raw = pd.DataFrame({"amount": ["$1,200", "300", "45.5", None], "flag": ["yes", "no", "Yes", None],
                        "order_date": ["2024-01-01", "2024-02-03", "2024-03-04", "2024-04-05"]})
    df, conv = ingestion.infer_types(raw)
    assert pd.api.types.is_numeric_dtype(df["amount"]) and df["amount"].iloc[0] == 1200
    assert str(df["flag"].dtype) == "boolean"
    assert pd.api.types.is_datetime64_any_dtype(df["order_date"])
    assert {c["column"] for c in conv} == {"amount", "flag", "order_date"}


def test_cleaning_is_non_destructive(sales):
    before = sales.copy()
    rep = cleaning.assess(sales)
    types = {i["type"] for i in rep["issues"]}
    assert {"duplicates", "missing", "inconsistent_categories"} <= types
    out, log = cleaning.apply_plan(sales, rep["recommended_plan"])
    pd.testing.assert_frame_equal(sales, before)  # original untouched
    assert out.duplicated().sum() == 0
    assert all(l["status"] in ("applied", "skipped") for l in log)
    assert cleaning.assess(out)["score"] >= rep["score"]


def test_eda_matches_pandas(sales):
    r = eda.run(sales)
    rev = next(s for s in r["numeric"] if s["column"] == "revenue")
    assert rev["mean"] == pytest.approx(sales["revenue"].mean())
    assert rev["median"] == pytest.approx(sales["revenue"].median())
    assert rev["skewness"] == pytest.approx(sales["revenue"].skew())
    assert r["findings"] and r["charts"]


def test_ttest_matches_scipy(churn):
    r = st.run(churn, "two_sample_t", {"value": "monthly_charges", "group": "churn"})
    g = {k: v["monthly_charges"].values for k, v in churn.groupby("churn")}
    t, p = stats.ttest_ind(*g.values(), equal_var=False)
    assert r["statistic"] == pytest.approx(t)
    assert r["p_value"] == pytest.approx(p)
    assert r["effect_size"]["name"] == "Cohen's d"


def test_chi_square_and_anova(churn):
    r = st.run(churn, "chi_square", {"a": "contract", "b": "churn"})
    assert r["significant"] and 0 <= r["effect_size"]["value"] <= 1
    a = st.run(churn, "anova", {"value": "monthly_charges", "group": "contract"})
    assert 0 <= a["p_value"] <= 1 and "posthoc" in a


def test_recommendation_logic(churn):
    recs = st.recommend(churn, ["monthly_charges", "contract"])
    assert recs[0]["test"] in ("anova", "kruskal")
    recs = st.recommend(churn, ["contract", "payment_method"])
    assert recs[0]["test"] == "chi_square"


def test_ab_test_direction(churn):
    d = churn.assign(variant=np.where(np.arange(len(churn)) % 2 == 0, "A", "B"))
    r = st.run(d, "ab_test", {"metric": "monthly_charges", "group": "variant", "control": "A"})
    assert 0 <= r["bayesian"]["prob_treatment_better"] <= 1


def test_sandbox_blocks_dangerous_code():
    for code in ["import os", "open('x')", "df.to_csv('x')", "().__class__", "import socket", "eval('1')"]:
        with pytest.raises(sandbox.SandboxError):
            sandbox.validate_python(code)
    for sql in ["DROP TABLE data", "select 1; delete from data", "attach database 'x' as y"]:
        with pytest.raises(sandbox.SandboxError):
            sandbox.validate_sql(sql)


def test_sandbox_executes_and_limits(sales):
    out = sandbox.run_python("result = df.groupby('region')['revenue'].sum().reset_index()", sales)
    assert out["status"]["ok"] and out["result"]["kind"] == "table"
    with pytest.raises(sandbox.SandboxError):
        sandbox.run_python("while True:\n    pass", sales.head(5), timeout=2)
    q = sandbox.run_sql("select region, sum(revenue) as r from data group by region", sales)
    assert len(q["result"]["rows"]) == sales["region"].nunique()


def test_number_verification():
    ev = {"result": {"rows": [["Laptop", 5430000.0, 46.74]]}}
    assert nlq.verify_numbers("Laptop leads with 5.43M (46.74%)", ev)["passed"]
    assert not nlq.verify_numbers("Laptop leads with 9,999,999", ev)["passed"]


def test_column_matching():
    cols = ["customer_rating", "units", "unit_price", "marketing_spend", "revenue"]
    assert nlq.match_columns("top customer segments", cols) == []
    assert nlq.match_columns("average units", cols) == ["units"]
    assert nlq.match_columns("marketing spend vs revenue", cols) == ["marketing_spend", "revenue"]
