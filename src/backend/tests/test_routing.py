"""Unit tests of the category-to-queue router."""
import pytest

from app.core.config import ROUTING_CONFIG_PATH, load_label_mapping
from app.services.routing import Router


@pytest.fixture()
def router() -> Router:
    """Build the router from the project routing config.

    Returns:
        The configured router.
    """
    return Router.from_file(ROUTING_CONFIG_PATH)


def test_every_label_has_queue(router):
    """Every label from the label mapping has a queue."""
    label2id, _ = load_label_mapping()
    router.validate_labels(list(label2id))


def test_confident_prediction_goes_to_category_queue(router):
    """A confident prediction goes to the category queue."""
    d = router.route("security_incident", 0.97)
    assert d.queue.queue_id == "SOC-INCIDENT"
    assert not d.needs_manual_review


def test_low_confidence_goes_to_triage(router):
    """A prediction below the threshold goes to manual triage."""
    d = router.route("billing", 0.30)
    assert d.queue.queue_id == router.fallback.queue_id
    assert d.needs_manual_review


def test_unknown_category_raises(router):
    """An unknown category raises KeyError."""
    with pytest.raises(KeyError):
        router.route("spam", 0.9)
