import json
from time import perf_counter

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.imdx.api import app
from src.imdx.config import KNOWN_AT_START_COLS, MODEL_VERSION


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as api_client:
        yield api_client


@pytest.fixture(scope="module")
def jobs():
    return pd.read_csv("data/train.csv", usecols=KNOWN_AT_START_COLS, nrows=1000).to_dict("records")


def test_landing_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "IMDX Failure Early Warning" in response.text
    assert f"Model {MODEL_VERSION}" in response.text
    assert 'href="/docs"' in response.text
    assert 'href="/health"' in response.text
    assert 'id="predict-form"' in response.text


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_version": MODEL_VERSION}


def test_predict_known_job_without_id(client, jobs):
    job = {key: value for key, value in jobs[0].items() if key != "job_id"}
    job["job_start_ts"] = "2026-07-07T12:25:00Z"
    response = client.post("/predict", json=job)
    assert response.status_code == 200
    prediction = response.json()
    assert set(prediction) == {"p_fail", "decision", "reasons", "model_version"}
    assert prediction["model_version"] == MODEL_VERSION
    assert 0 <= prediction["p_fail"] <= 1
    assert prediction["decision"] in ("ok", "alert")
    assert len(prediction["reasons"]) == 3
    assert all(r["direction"] in {"increases_risk", "decreases_risk", "neutral"} for r in prediction["reasons"])


def test_predict_review_explains_both_ood_triggers(client, jobs):
    response = client.post("/predict", json={**jobs[0], "tenant_id": "new_tenant", "size_mb": 1_000_000})
    assert response.status_code == 200
    prediction = response.json()
    assert prediction["decision"] == "review"
    assert len(prediction["reasons"]) == 5
    assert {r["feature"]: r["direction"] for r in prediction["reasons"][3:]} == {
        "tenant_id": "ood_unseen_value",
        "size_mb": "ood_above_training_limit",
    }


@pytest.mark.parametrize("changes", [
    {"hour_of_day": 24}, {"day_of_week": -1}, {"quota_warning": 2}, {"size_mb": -1},
    {"chunk_size_mb": 0}, {"dest_latency_ms": -1}, {"concurrent_jobs": -1}, {"queue_depth": -1},
    {"job_start_ts": "2026-07-34T12:25:00Z"}, {"job_start_ts": "2026-07-07"},
    {"concurrent_jobs": "2"}, {"quota_warning": True}, {"failed": 1}, {"file_type": " "},
])
def test_predict_bad_input(client, jobs, changes):
    response = client.post("/predict", json={**jobs[0], **changes})
    assert response.status_code == 422


def test_predict_nonfinite_number_returns_422(client, jobs):
    body = json.dumps({**jobs[0], "size_mb": "overflow"}).replace('"overflow"', "1e999")
    response = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_predict_batch_real_rows_under_two_seconds(client, jobs):
    start = perf_counter()
    response = client.post("/predict/batch", json={"jobs": jobs})
    elapsed = perf_counter() - start
    print(f"/predict/batch: {len(jobs):,} real rows in {elapsed:.3f} seconds")
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == len(data["predictions"]) == 1000
    assert data["model_version"] == MODEL_VERSION
    assert elapsed < 2.0


def test_predict_batch_empty(client):
    response = client.post("/predict/batch", json={"jobs": []})
    assert response.status_code == 200
    assert response.json() == {"predictions": [], "count": 0, "model_version": MODEL_VERSION}


def test_predict_batch_bad_row(client, jobs):
    response = client.post("/predict/batch", json={"jobs": [jobs[0], {**jobs[1], "queue_depth": "deep"}]})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "jobs", 1, "queue_depth"]
