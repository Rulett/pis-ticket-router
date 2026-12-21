"""API integration tests covering the full path from ticket input to queue choice.

The tests use the lightweight baseline model, trained in the fixture if missing,
so they run in CI without a GPU and without mBERT weights.
"""
import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """Start the API with the baseline model and a temporary file store.

    Args:
        tmp_path_factory: Pytest factory for temporary directories.

    Yields:
        A test client bound to the running application.
    """
    if not (ROOT / "models" / "baseline" / "model.joblib").exists():
        subprocess.run([sys.executable, str(ROOT / "src" / "backend" / "ml" / "train_baseline.py")], check=True, cwd=ROOT)
    os.environ["MODEL_BACKEND"] = "tfidf"
    os.environ["MODEL_DIR"] = str(ROOT / "models" / "baseline")
    os.environ["LOG_DIR"] = str(tmp_path_factory.mktemp("logs"))
    os.environ.pop("DATABASE_URL", None)
    import app.main as main

    importlib.reload(main)
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    """Health endpoint reports a loaded model."""
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_classify_routes_to_queue(client):
    """A billing ticket is classified, routed and gets a request id."""
    r = client.post("/v1/tickets/classify", json={
        "subject": "Списали дважды",
        "body": "Подскажите, пожалуйста, почему по счёту за подписку прошла двойная оплата и как вернуть средства"})
    assert r.status_code == 200
    data = r.json()
    assert data["category"] == "billing"
    assert abs(sum(data["probabilities"].values()) - 1) < 1e-2
    assert data["queue"]["queue_id"] in {"FIN-BILLING", "L1-TRIAGE"}
    assert "X-Request-ID" in r.headers


def test_empty_body_rejected(client):
    """An empty body returns a 422 validation error."""
    r = client.post("/v1/tickets/classify", json={"subject": "Тема", "body": ""})
    assert r.status_code == 422
    assert r.json()["error"] == "validation_error"


def test_single_word_rejected(client):
    """A one-word body is rejected as too short."""
    r = client.post("/v1/tickets/classify", json={"body": "помогите"})
    assert r.status_code == 422


def test_batch(client):
    """Batch endpoint returns one result per ticket."""
    body = {"tickets": [{"body": "Не могу войти в аккаунт, пароль не подходит"},
                        {"body": "Приложение вылетает с ошибкой при открытии отчёта"}]}
    r = client.post("/v1/tickets/classify/batch", json=body)
    assert r.status_code == 200
    assert len(r.json()["results"]) == 2


def test_batch_limit(client):
    """Batches larger than 32 tickets are rejected."""
    r = client.post("/v1/tickets/classify/batch", json={"tickets": [{"body": "текст обращения"}] * 33})
    assert r.status_code == 422


def test_request_is_logged(client):
    """Every classification is saved to the store."""
    client.post("/v1/tickets/classify", json={"body": "Нужен акт сверки за квартал"})
    log = Path(os.environ["LOG_DIR"]) / "requests.jsonl"
    assert log.exists() and log.read_text(encoding="utf-8").strip()


def test_feedback_saved(client):
    """An operator can correct the category of a classified ticket."""
    rid = client.post("/v1/tickets/classify", json={"body": "Не могу войти в аккаунт, пароль не подходит"},
                      headers={"X-Request-ID": "fb-test-1"}).json()["request_id"]
    r = client.post(f"/v1/tickets/{rid}/feedback", json={"correct_category": "security_incident"})
    assert r.status_code == 201
    assert r.json()["correct_category"] == "security_incident"


def test_feedback_unknown_ticket(client):
    """Feedback for a ticket that was never classified returns 404."""
    r = client.post("/v1/tickets/missing/feedback", json={"correct_category": "billing"})
    assert r.status_code == 404


def test_feedback_unknown_category(client):
    """Feedback with a category outside the routing config returns 422."""
    r = client.post("/v1/tickets/fb-test-1/feedback", json={"correct_category": "spam"})
    assert r.status_code == 422


def test_openapi_available(client):
    """OpenAPI schema lists the public endpoints."""
    paths = client.get("/openapi.json").json()["paths"]
    assert "/v1/tickets/classify" in paths and "/health" in paths
