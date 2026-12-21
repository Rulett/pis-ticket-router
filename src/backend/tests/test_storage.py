"""Tests of the prediction and feedback stores.

``SqlStore`` runs on a SQLite file migrated with Alembic and, when the
``TEST_DATABASE_URL`` variable is set (as in CI), also on PostgreSQL.
"""
import os
import uuid

import pytest

from app.db.migrate import upgrade_database
from app.db.storage import FeedbackRecord, JsonlStore, PredictionRecord, SqlStore

SQL_URLS = ["sqlite"] + ([os.environ["TEST_DATABASE_URL"]] if os.getenv("TEST_DATABASE_URL") else [])


def make_record(request_id: str, category: str = "billing") -> PredictionRecord:
    """Build a prediction record for tests.

    Args:
        request_id: Id of the ticket.
        category: Predicted category.

    Returns:
        A filled record.
    """
    return PredictionRecord(request_id=request_id, subject="Двойное списание", body="Списали оплату дважды",
                            category=category, confidence=0.93, queue_id="FIN-BILLING", manual_review=False,
                            model="tfidf_logreg", latency_ms=1.5)


@pytest.fixture(params=["jsonl"] + SQL_URLS)
def store(request, tmp_path):
    """Create each kind of store.

    Args:
        request: Pytest request with the store kind or database URL.
        tmp_path: Temporary directory for the file store.

    Yields:
        An empty store.
    """
    if request.param == "jsonl":
        s = JsonlStore(tmp_path)
    else:
        url = f"sqlite:///{tmp_path / 'test.db'}" if request.param == "sqlite" else request.param
        upgrade_database(url)
        s = SqlStore(url)
    yield s
    s.close()


def test_prediction_roundtrip(store):
    """A saved prediction can be read back by its request id."""
    rid = uuid.uuid4().hex
    store.save_predictions([make_record(rid)])
    found = store.get_prediction(rid)
    assert found is not None and found.category == "billing" and found.body == "Списали оплату дважды"
    assert store.get_prediction("missing-" + rid) is None


def test_latest_feedback_is_exported(store):
    """Only tickets with feedback are exported, with the latest operator category."""
    rid, other = uuid.uuid4().hex, uuid.uuid4().hex
    store.save_predictions([make_record(rid), make_record(other)])
    store.save_feedback(FeedbackRecord(request_id=rid, correct_category="tech_support"))
    store.save_feedback(FeedbackRecord(request_id=rid, correct_category="access", comment="уточнено"))
    rows = [r for r in store.labelled_tickets() if r["request_id"] in {rid, other}]
    assert rows == [{"request_id": rid, "subject": "Двойное списание", "body": "Списали оплату дважды",
                     "predicted": "billing", "label": "access"}]
