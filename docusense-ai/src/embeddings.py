import re
from sentence_transformers import SentenceTransformer

_MODEL_CACHE: dict[str, SentenceTransformer] = {}

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def get_embedding_model(embed_model_id: str) -> SentenceTransformer:
    """Lazy-loads and caches SentenceTransformer bi-encoders in RAM."""
    if embed_model_id not in _MODEL_CACHE:
        try:
            _MODEL_CACHE[embed_model_id] = SentenceTransformer(
                embed_model_id, local_files_only=True
            )
        except OSError:
            _MODEL_CACHE[embed_model_id] = SentenceTransformer(
                embed_model_id, local_files_only=False
            )
    return _MODEL_CACHE[embed_model_id]


def embed_texts(
    texts: list[str],
    embed_model_id: str,
    is_query: bool = False,
) -> list[list[float]]:
    """Encodes texts into L2-normalized dense vectors.

    When is_query=True and using a BAAI/bge-* model, prepends the standard
    retrieval instruction prefix to prevent single-word embedding drift.
    """
    if not texts:
        return []

    model = get_embedding_model(embed_model_id)
    processed_texts = list(texts)

    if is_query and "bge" in embed_model_id.lower():
        processed_texts = [
            t if t.startswith(BGE_QUERY_PREFIX) else f"{BGE_QUERY_PREFIX}{t.strip()}"
            for t in processed_texts
        ]

    embeddings = model.encode(
        processed_texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return embeddings.tolist()


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenizes text and normalizes plural suffixes ('certificates' -> 'certificate')."""
    if not text or not text.strip():
        return []

    tokens = re.findall(r"\b\w+\b", text.lower())
    normalized: list[str] = []

    for tok in tokens:
        if len(tok) > 4 and tok.endswith("ies"):
            tok = tok[:-3] + "y"
        elif len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
            tok = tok[:-1]
        normalized.append(tok)

    return normalized
