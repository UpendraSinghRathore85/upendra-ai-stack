from sentence_transformers import SentenceTransformer

_EMBED_CACHE: dict[str, SentenceTransformer] = {}


def get_embedder(model_id: str) -> SentenceTransformer:
    """Loads and caches the requested Bi-Encoder model in memory."""
    if model_id not in _EMBED_CACHE:
        _EMBED_CACHE[model_id] = SentenceTransformer(model_id)
    return _EMBED_CACHE[model_id]


def embed_texts(texts: list[str], model_id: str) -> list[list[float]]:
    """Encodes a list of strings into L2-normalized dense vectors."""
    if not texts:
        return []
    embedder = get_embedder(model_id)
    return embedder.encode(texts, normalize_embeddings=True).tolist()
