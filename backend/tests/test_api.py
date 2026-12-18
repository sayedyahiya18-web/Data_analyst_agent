"""End-to-end workflow through the HTTP API."""
import io

from conftest import wait_job


def test_health(client):
    assert client.get("/api/health").json()["status"] == "ok"


def test_auth_required(client):
    assert client.get("/api/datasets").status_code == 401


def test_upload_and_explore(client, admin):
    csv = "date,region,sales,cost\n2024-01-01,North,100,40\n2024-01-02,South,$1,200,50\n2024-01-03,North,90,\n"
    # quoted value with a thousands separator
    csv = csv.replace("$1,200", '"$1,200"')
    r = client.post("/api/datasets/upload", headers=admin, files={"file": ("t.csv", io.BytesIO(csv.encode()), "text/csv")},
                    data={"name": "tiny"})
    assert r.status_code == 200, r.text
    ds = r.json()
    assert ds["n_rows"] == 3 and ds["n_cols"] == 4
    sch = client.get(f"/api/datasets/{ds['id']}/schema", headers=admin).json()
    types = {c["name"]: c["semantic_type"] for c in sch["columns"]}
    assert types["date"] == "datetime"
    prev = client.get(f"/api/datasets/{ds['id']}/preview?search=north", headers=admin).json()
    assert prev["total_rows"] == 2
    bad = client.post("/api/datasets/upload", headers=admin, files={"file": ("x.exe", io.BytesIO(b"x"), "app/x")})
    assert bad.status_code == 400


def test_cleaning_requires_approval(client, admin, sales_id):
    a = client.get(f"/api/cleaning/{sales_id}/assess", headers=admin).json()
    plan = a["recommended_plan"]
    pv = client.post(f"/api/cleaning/{sales_id}/preview", headers=admin, json={"plan": plan}).json()
    assert pv["comparison"]["rows_after"] < pv["comparison"]["rows_before"]
    r = client.post(f"/api/cleaning/{sales_id}/apply", headers=admin, json={"plan": plan, "approve": False}).json()
    v = r["version"]["version"]
    d = client.get(f"/api/datasets/{sales_id}", headers=admin).json()
    assert d["current_version"] == 1 and v in d["pending_versions"]  # original still current
    assert client.post(f"/api/datasets/{sales_id}/current/{v}", headers=admin).status_code == 400
    d = client.post(f"/api/datasets/{sales_id}/versions/{v}/approve", headers=admin).json()
    assert d["current_version"] == v


def test_eda_stats_insights(client, admin, sales_id, churn_id):
    j = client.post(f"/api/eda/{sales_id}/run", headers=admin, json={}).json()
    wait_job(client, admin, j["job_id"])
    latest = client.get(f"/api/eda/{sales_id}/latest", headers=admin).json()
    assert latest["result"]["findings"]
    rec = client.post(f"/api/stats/{churn_id}/recommend", headers=admin,
                      json={"variables": ["monthly_charges", "churn"]}).json()
    r = client.post(f"/api/stats/{churn_id}/run", headers=admin, json={"test": rec[0]["test"], "params": rec[0]["params"]})
    assert r.status_code == 200 and 0 <= r.json()["p_value"] <= 1
    bad = client.post(f"/api/stats/{churn_id}/run", headers=admin, json={"test": "anova", "params": {"value": "nope", "group": "x"}})
    assert bad.status_code == 400
    ins = client.post(f"/api/insights/{sales_id}/run", headers=admin, json={}).json()
    assert ins["metric"] == "revenue" and ins["insights"]
    ids = {i["id"] for i in ins["insights"]}
    assert all(set(r["evidence"]) <= ids for r in ins["recommendations"])


def test_chat(client, admin, sales_id):
    s = client.post("/api/chat/sessions", headers=admin, json={"dataset_id": sales_id}).json()
    r = client.post(f"/api/chat/sessions/{s['id']}/messages", headers=admin,
                    json={"content": "Which product generated the highest revenue?"}).json()
    p = r["assistant"]["payload"]
    assert p["language"] == "python" and "groupby" in p["code"]
    assert p["validation"]["passed"] and p["result"]["rows"]
    r2 = client.post(f"/api/chat/sessions/{s['id']}/messages", headers=admin, json={"content": "what about by region?"}).json()
    assert "region" in (r2["assistant"]["payload"].get("code") or "")
    ex = client.post("/api/chat/execute", headers=admin,
                     json={"dataset_id": sales_id, "language": "sql", "code": "select count(*) n from data"}).json()
    assert ex["status"]["ok"]
    blocked = client.post("/api/chat/execute", headers=admin,
                          json={"dataset_id": sales_id, "language": "python", "code": "import os"}).json()
    assert not blocked["status"]["ok"]


def test_ml_lifecycle(client, admin, churn_id):
    sug = client.get(f"/api/ml/{churn_id}/suggest", headers=admin).json()
    assert sug["suggested"] == "churn" and "customer_id" not in sug["features"]
    j = client.post("/api/ml/train", headers=admin, json={"dataset_id": churn_id, "target": "churn", "tune": False}).json()
    res = wait_job(client, admin, j["job_id"], 600)["result"]
    mid = res["model_id"]
    m = client.get(f"/api/ml/models/{mid}", headers=admin).json()
    assert m["task"] == "classification" and 0.5 < m["metrics"]["roc_auc"] <= 1
    pred = client.post("/api/predict/batch", headers=admin, json={"model_id": mid, "dataset_id": churn_id}).json()
    assert "prediction" in pred["preview"]["columns"]
    one = client.post("/api/predict/batch", headers=admin, json={"model_id": mid, "rows": [{
        "gender": "Male", "age": 40, "tenure_months": 2, "contract": "Month-to-month", "internet_service": "Fiber",
        "payment_method": "Electronic check", "monthly_charges": 110, "total_charges": 220, "support_calls": 5}]}).json()
    assert one["preview"]["rows"]
    loc = client.post("/api/explain/local", headers=admin, json={"model_id": mid, "row_index": 3}).json()
    assert loc["contributions"] and loc["chart"]
    lime = client.post("/api/explain/local", headers=admin, json={"model_id": mid, "row_index": 3, "method": "lime"})
    assert lime.status_code == 200, lime.text
    g = client.post("/api/explain/global", headers=admin, json={"model_id": mid, "n": 150}).json()
    wait_job(client, admin, g["job_id"])
    assert client.get(f"/api/explain/latest/{mid}", headers=admin).json()["result"]["importance"]
    bias = client.post("/api/explain/bias", headers=admin, json={"model_id": mid}).json()
    assert {a["attribute"] for a in bias["attributes"]} >= {"gender"}
    w = client.post("/api/whatif/simulate", headers=admin, json={"model_id": mid, "scenarios": [
        {"name": "price cut", "changes": [{"feature": "monthly_charges", "op": "pct", "value": -10}]}]}).json()
    assert w["simulated"] is True and len(w["scenarios"]) == 1
    mon = client.post("/api/monitoring/model", headers=admin, json={"model_id": mid, "dataset_id": churn_id}).json()
    wait_job(client, admin, mon["job_id"])
    recs = client.get(f"/api/monitoring/records?model_id={mid}", headers=admin).json()
    assert recs and recs[0]["status"] in ("ok", "warning", "alert")


def test_forecast_and_anomalies(client, admin, sales_id):
    j = client.post("/api/predict/forecast", headers=admin,
                    json={"dataset_id": sales_id, "date_col": "order_date", "value_col": "revenue", "horizon": 8}).json()
    wait_job(client, admin, j["job_id"])
    an = client.post("/api/predict/anomalies", headers=admin, json={"dataset_id": sales_id}).json()
    assert an["n_anomalies"] > 0 and an["top"]["rows"]


def test_reports_export(client, admin, sales_id):
    r = client.post("/api/reports", headers=admin, json={"dataset_id": sales_id}).json()
    assert r["content"]["executive_summary"] and r["content"]["sections"]
    for fmt, magic in (("pdf", b"%PDF"), ("xlsx", b"PK"), ("pptx", b"PK"), ("csv", b"section")):
        f = client.get(f"/api/reports/{r['id']}/export?format={fmt}", headers=admin)
        assert f.status_code == 200 and f.content.startswith(magic), fmt


def test_agents_workflow(client, admin, churn_id):
    p = client.post("/api/agents/plan", headers=admin, json={"dataset_id": churn_id, "objective": "predict churn"}).json()
    assert p["objective_kind"] == "prediction" and p["target"] == "churn"
    j = client.post("/api/agents/run", headers=admin,
                    json={"dataset_id": churn_id, "objective": "predict churn", "tune": False}).json()
    res = wait_job(client, admin, j["job_id"], 900)["result"]
    statuses = {t["agent"]: t["status"] for t in res["trace"]}
    assert statuses["Machine Learning"] == "succeeded" and statuses["Validation"] in ("succeeded", "failed")
    assert res["report_id"] and res["validation"]
    hist = client.get("/api/history?kind=agent_run", headers=admin).json()
    assert hist["total"] >= 1


def test_rbac_and_isolation(client, admin, analyst, sales_id):
    assert client.get(f"/api/datasets/{sales_id}", headers=analyst).status_code == 403
    assert client.get("/api/audit", headers=analyst).status_code == 403
    users = client.get("/api/auth/users", headers=admin).json()
    aid = next(u["id"] for u in users if u["email"] == "analyst@example.com")
    client.patch(f"/api/datasets/{sales_id}", headers=admin, json={"shared_with_emails": ["analyst@example.com"]})
    assert client.get(f"/api/datasets/{sales_id}", headers=analyst).status_code == 200
    # shared users can read but not modify
    assert client.patch(f"/api/datasets/{sales_id}", headers=analyst, json={"name": "x"}).status_code == 403
    client.patch(f"/api/auth/users/{aid}", headers=admin, json={"role": "viewer"})
    assert client.post("/api/samples/retail_sales", headers=analyst).status_code == 403
    assert client.delete(f"/api/datasets/{sales_id}", headers=admin).status_code == 400  # needs confirm
    assert any(a["action"] == "auth.login" or a["action"] == "auth.register"
               for a in client.get("/api/audit", headers=admin).json())


def test_settings_secrets_masked(client, admin):
    s = client.put("/api/settings", headers=admin, json={"openai_key": "sk-test-1234567890abcdef", "llm_provider": "none"}).json()
    assert s["openai_key"].startswith("sk-t") and "1234567890" not in s["openai_key"]
    b = client.post("/api/backup", headers=admin).json()
    assert b["size_bytes"] > 0
