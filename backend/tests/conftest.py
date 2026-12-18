import os
import sys
import tempfile
import time
from pathlib import Path

import pytest

_tmp = Path(tempfile.mkdtemp(prefix="adip-test-"))
os.environ["DATA_DIR"] = str(_tmp)
os.environ["DATABASE_URL"] = f"sqlite:///{(_tmp / 'test.db').as_posix()}"
os.environ["LLM_PROVIDER"] = "none"
os.environ["REDIS_URL"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


def _register(client, email, password="password123"):
    r = client.post("/api/auth/register", json={"email": email, "password": password, "full_name": "Test"})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture(scope="session")
def admin(client):
    return _register(client, "admin@example.com")


@pytest.fixture(scope="session")
def analyst(client, admin):
    return _register(client, "analyst@example.com")


@pytest.fixture(scope="session")
def sales_id(client, admin):
    r = client.post("/api/samples/retail_sales", headers=admin)
    assert r.status_code == 200, r.text
    return r.json()["id"]


@pytest.fixture(scope="session")
def churn_id(client, admin):
    r = client.post("/api/samples/customer_churn", headers=admin)
    assert r.status_code == 200, r.text
    return r.json()["id"]


def wait_job(client, headers, job_id, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/api/jobs/{job_id}", headers=headers).json()
        if j["status"] in ("succeeded", "failed"):
            assert j["status"] == "succeeded", j
            return j
        time.sleep(0.5)
    raise TimeoutError(job_id)
