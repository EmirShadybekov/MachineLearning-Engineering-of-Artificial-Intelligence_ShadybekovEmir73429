"""
Lab 10: Task 3 - FastAPI Endpoint Tests using TestClient
Course: Machine Learning [CII5SE039CI], Group 03
Author: Emir Shadybekov (Album: 73429)
"""

import os
import sys
import json
import numpy as np
from fastapi.testclient import TestClient

LAB10_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, LAB10_DIR)

from app import app


def test_health_endpoint():
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True


def test_predict_valid_request_and_logging(tmp_path, monkeypatch):
    log_file = tmp_path / "test_requests.jsonl"
    monkeypatch.setenv("REQUEST_LOG_PATH", str(log_file))

    img = np.zeros((28, 28), dtype=np.float32).tolist()
    with TestClient(app) as client:
        resp = client.post("/predict", json={"image": img})
        assert resp.status_code == 200
        body = resp.json()
        assert 0 <= body["prediction"] < 10
        assert len(body["probabilities"]) == 10
        assert abs(sum(body["probabilities"]) - 1.0) < 1e-4
        assert body["latency_ms"] > 0

    assert log_file.exists()
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert "input_hash" in entry and "confidence" in entry and "latency_ms" in entry


def test_predict_invalid_shape_returns_400():
    bad_img = np.zeros((14, 14), dtype=np.float32).tolist()
    with TestClient(app) as client:
        resp = client.post("/predict", json={"image": bad_img})
        assert resp.status_code == 400


def test_predict_out_of_range_returns_400():
    raw_img = np.full((28, 28), 200.0, dtype=np.float32).tolist()
    with TestClient(app) as client:
        resp = client.post("/predict", json={"image": raw_img})
        assert resp.status_code == 400


def test_predict_malformed_json_returns_400():
    with TestClient(app) as client:
        resp = client.post("/predict", json={"wrong_field": []})
        assert resp.status_code == 400
