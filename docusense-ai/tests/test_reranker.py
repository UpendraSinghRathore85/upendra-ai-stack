"""Fast unit tests for src/reranker.py using mocked CrossEncoder."""

from unittest.mock import MagicMock
import numpy as np
import pytest
import src.reranker as rr

RERANK_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@pytest.fixture(autouse=True)
def clear_rerank_cache(monkeypatch):
    """Ensures each test starts with a clean _RERANK_CACHE."""
    monkeypatch.setattr(rr, "_RERANK_CACHE", {})


def test_sigmoid_bounds():
    probs = rr._sigmoid(np.array([-10.0, 0.0, 10.0]))
    assert np.isclose(probs[0], 0.0, atol=1e-3)
    assert np.isclose(probs[1], 0.5, atol=1e-5)
    assert np.isclose(probs[2], 1.0, atol=1e-3)


def test_get_reranker_none_returns_none(monkeypatch):
    mock_cls = MagicMock()
    monkeypatch.setattr(rr, "CrossEncoder", mock_cls)

    assert rr.get_reranker(None) is None
    assert rr.get_reranker("") is None
    mock_cls.assert_not_called()


def test_rerank_candidates_bypass_when_none():
    candidates = [
        {"text": "First", "final_score": 60.0},
        {"text": "Second", "final_score": 50.0},
    ]
    assert rr.rerank_candidates("query", candidates, None) == candidates


def test_rerank_candidates_reorders_without_mutating_input(monkeypatch):
    mock_instance = MagicMock()
    mock_instance.predict.return_value = np.array([-2.0, 3.0])
    monkeypatch.setattr(rr, "CrossEncoder", MagicMock(return_value=mock_instance))

    candidates = [
        {"text": "Irrelevant cookie recipe.", "final_score": 80.0},
        {"text": "AWS Cloud Practitioner certification.", "final_score": 70.0},
    ]
    ranked = rr.rerank_candidates("AWS training", candidates, RERANK_ID)

    assert RERANK_ID in rr._RERANK_CACHE
    assert ranked[0]["text"] == "AWS Cloud Practitioner certification."
    assert ranked[0]["final_score"] > ranked[1]["final_score"]
    assert candidates[0]["final_score"] == 80.0
