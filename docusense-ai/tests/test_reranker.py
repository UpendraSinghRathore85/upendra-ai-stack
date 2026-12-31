import numpy as np
from unittest.mock import MagicMock
import src.reranker as rr


def test_sigmoid_bounds():
    logits = np.array([-100.0, 0.0, 100.0])
    probs = rr._sigmoid(logits)
    assert np.isclose(probs[0], 0.0, atol=1e-6)
    assert np.isclose(probs[1], 0.5)
    assert np.isclose(probs[2], 1.0, atol=1e-6)


def test_get_reranker_none_returns_none():
    assert rr.get_reranker(None) is None
    assert rr.get_reranker("") is None


def test_rerank_candidates_bypass_when_none():
    candidates = [
        {"text": "Doc A", "final_score": 40.0},
        {"text": "Doc B", "final_score": 80.0},
    ]
    result = rr.rerank_candidates("certificates", candidates, None)
    assert result == candidates


def test_rerank_candidates_reorders_without_mutating_input(monkeypatch):
    fake_model = MagicMock()
    # Multi-word query (>= 3 words) -> pure Cross-Encoder Sigmoid scoring
    # Logit -2.0 -> ~11.9%, Logit +2.0 -> ~88.1%
    fake_model.predict.return_value = np.array([-2.0, 2.0])
    monkeypatch.setitem(rr._RERANK_CACHE, "mock-reranker", fake_model)

    original = [
        {"text": "Irrelevant finance note", "final_score": 70.0},
        {"text": "AWS Cloud Practitioner Certificate 2026", "final_score": 50.0},
    ]

    reranked = rr.rerank_candidates("my certificates in 2026", original, "mock-reranker")

    # Verify original list was not mutated
    assert original[0]["final_score"] == 70.0
    assert original[1]["final_score"] == 50.0

    # Verify descending reorder based on pure Cross-Encoder probabilities
    assert reranked[0]["text"] == "AWS Cloud Practitioner Certificate 2026"
    assert reranked[0]["final_score"] == 88.1
    assert reranked[1]["final_score"] == 11.9


def test_rerank_candidates_blends_stage1_score_for_short_keyword_queries(monkeypatch):
    fake_model = MagicMock()
    # Logit -1.8 -> Sigmoid ~14.185% (would fall below 15% cutoff without short-query blend)
    fake_model.predict.return_value = np.array([-1.8])
    monkeypatch.setitem(rr._RERANK_CACHE, "mock-reranker", fake_model)

    candidates = [
        {"text": "CERTIFICATE OF COMPLETION AWS Cloud", "final_score": 60.0},
    ]

    # 1-word query ("certificates") triggers 60/40 Stage-2 / Stage-1 blend:
    # 0.60 * 14.185 + 0.40 * 60.0 = 8.511 + 24.0 = 32.5%
    reranked = rr.rerank_candidates("certificates", candidates, "mock-reranker")

    assert len(reranked) == 1
    assert reranked[0]["final_score"] == 32.5
