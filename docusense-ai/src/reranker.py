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
        try:
            _RERANK_CACHE[model_id] = CrossEncoder(model_id, local_files_only=True)
        except OSError:
            _RERANK_CACHE[model_id] = CrossEncoder(model_id, local_files_only=False)
    return _RERANK_CACHE[model_id]


def rerank_candidates(
    query: str,
    candidates: list[dict],
    rerank_model_id: str | None,
) -> list[dict]:
    """Re-scores and sorts Stage-1 candidates using a Cross-Encoder.

    For short keyword queries (1–2 words), blends the Cross-Encoder score with
    the Stage-1 hybrid score so single-word plural queries (e.g., 'certificates')
    are not vetoed by MS MARCO question-biased logits.
    """
    reranker = get_reranker(rerank_model_id)
    if not reranker or not candidates or not query.strip():
        return candidates

    pairs = [[query, item["text"]] for item in candidates]
    raw_logits = np.asarray(reranker.predict(pairs), dtype=float)
    probabilities = _sigmoid(raw_logits)

    is_short_keyword_query = len(query.strip().split()) <= 2

    reranked = []
    for candidate, prob in zip(candidates, probabilities):
        updated = candidate.copy()
        rerank_pct = float(prob) * 100.0
        stage1_pct = float(candidate.get("final_score", 0.0))

        if is_short_keyword_query and stage1_pct > 0.0:
            blended = (0.60 * rerank_pct) + (0.40 * stage1_pct)
            updated["final_score"] = round(blended, 1)
        else:
            updated["final_score"] = round(rerank_pct, 1)

        reranked.append(updated)

    return sorted(reranked, key=lambda x: x["final_score"], reverse=True)
