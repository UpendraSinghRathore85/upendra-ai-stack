"""Stage-2 Cross-Encoder reranking module for DocuSense AI."""

import numpy as np
from sentence_transformers import CrossEncoder

_RERANK_CACHE: dict[str, CrossEncoder] = {}


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    """Converts raw Cross-Encoder logits into probabilities between 0 and 1."""
    return 1.0 / (1.0 + np.exp(-logits))


def get_reranker(model_id: str | None) -> CrossEncoder | None:
    """Loads and caches a CrossEncoder model in memory.

    Args:
        model_id: Hugging Face model identifier, or None to bypass reranking.

    Returns:
        Cached CrossEncoder instance, or None if model_id is None/empty.
    """
    if not model_id:
        return None
    if model_id not in _RERANK_CACHE:
        _RERANK_CACHE[model_id] = CrossEncoder(model_id)
    return _RERANK_CACHE[model_id]


def rerank_candidates(
    query: str,
    candidates: list[dict],
    rerank_model_id: str | None,
) -> list[dict]:
    """Re-scores and sorts Stage-1 candidates using a Cross-Encoder.

    Args:
        query: User search query string.
        candidates: List of candidate dicts containing at least a 'text' key.
        rerank_model_id: CrossEncoder model ID or None.

    Returns:
        Candidates sorted in descending order by 'final_score' (0–100%).
    """
    reranker = get_reranker(rerank_model_id)
    if not reranker or not candidates or not query.strip():
        return candidates

    pairs = [[query, item["text"]] for item in candidates]
    raw_logits = np.asarray(reranker.predict(pairs), dtype=float)
    probabilities = _sigmoid(raw_logits)

    reranked = []
    for candidate, prob in zip(candidates, probabilities):
        updated = candidate.copy()
        updated["final_score"] = round(float(prob) * 100.0, 1)
        reranked.append(updated)

    return sorted(reranked, key=lambda x: x["final_score"], reverse=True)
