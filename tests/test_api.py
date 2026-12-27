import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api import routes


@pytest.fixture
def client(pipeline):
    app = FastAPI()
    app.include_router(routes.router, prefix="/api/v1")
    app.state.pipeline = pipeline
    return TestClient(app)


def test_health_reports_index_and_model(client):
    body = client.get("/api/v1/health").json()
    assert body["status"] == "ok" and body["index"]["acts"] == 2 and body["llm"] == "fake"


def test_health_explains_failed_startup(client):
    client.app.state.pipeline = None
    client.app.state.startup_error = "FileNotFoundError: model"
    assert client.get("/api/v1/health").json()["status"] == "degraded"
    assert client.post("/api/v1/query", json={"query": "Ile dni urlopu?"}).status_code == 503


def test_query(client):
    body = client.post("/api/v1/query", json={"query": "Ile dni urlopu ma pracownik?"}).json()
    assert body["answer"].startswith("Urlop wynosi")
    assert body["sources"][0]["label"] == "Art. 154"


@pytest.mark.parametrize("payload", [{"query": "  "}, {"query": "Ile dni?", "top_k": 0}, {"query": "a" * 1001}])
def test_invalid_input_is_rejected(client, payload):
    assert client.post("/api/v1/query", json=payload).status_code == 422


def test_stream_is_valid_sse(client):
    response = client.post("/api/v1/query/stream", json={"query": "Ile dni urlopu ma pracownik?"})
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert events[-1]["type"] == "done" and events[-1]["sources"]


def test_internal_errors_are_not_leaked(client, pipeline, monkeypatch):
    monkeypatch.setattr(pipeline.retriever, "search", lambda *_: 1 / 0)
    response = client.post("/api/v1/query/stream", json={"query": "Ile dni urlopu?"})
    assert "ZeroDivisionError" not in response.text and '"error"' in response.text
    assert client.post("/api/v1/query", json={"query": "Ile dni urlopu?"}).status_code == 500


def test_update_requires_token(client, monkeypatch):
    assert client.post("/api/v1/update", json={}).status_code == 403
    monkeypatch.setattr(routes, "ADMIN_TOKEN", "sekret")
    assert client.post("/api/v1/update", json={}, headers={"X-Admin-Token": "zły".encode()}).status_code == 401
