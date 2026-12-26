import numpy as np
from src.embeddings import embed_texts, get_embedder, _EMBED_CACHE

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"


def test_embed_texts_empty_returns_empty():
    assert embed_texts([], MODEL_ID) == []


def test_get_embedder_caches_model_instance():
    model_first = get_embedder(MODEL_ID)
    model_second = get_embedder(MODEL_ID)
    assert MODEL_ID in _EMBED_CACHE
    assert model_first is model_second


def test_embed_texts_output_shape_and_unit_norm():
    texts = [
        "AWS Cloud Practitioner certification completed.",
        "Regularization prevents overfitting in neural networks.",
    ]
    vectors = embed_texts(texts, MODEL_ID)

    assert len(vectors) == 2
    assert len(vectors[0]) == 384
    assert isinstance(vectors[0][0], float)

    # Verify L2 normalization (vector magnitude equals 1.0)
    norm = np.linalg.norm(vectors[0])
    assert np.isclose(norm, 1.0, atol=1e-4)
