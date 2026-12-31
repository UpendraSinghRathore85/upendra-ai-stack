import numpy as np
from unittest.mock import MagicMock
import src.embeddings as embeddings


def test_embed_texts_empty_returns_empty():
    assert embeddings.embed_texts([], "BAAI/bge-small-en-v1.5") == []


def test_embed_texts_applies_bge_prefix_only_when_is_query_true(monkeypatch):
    captured_inputs = []

    class FakeModel:
        def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
            captured_inputs.append(list(texts))
            return np.ones((len(texts), 4), dtype=np.float32)

    monkeypatch.setitem(embeddings._MODEL_CACHE, "BAAI/bge-small-en-v1.5", FakeModel())

    # 1. Document encoding (is_query=False) -> NO prefix
    doc_vecs = embeddings.embed_texts(["CERTIFICATE OF COMPLETION"], "BAAI/bge-small-en-v1.5", is_query=False)
    assert len(doc_vecs) == 1
    assert captured_inputs[0] == ["CERTIFICATE OF COMPLETION"]

    # 2. Query encoding (is_query=True) -> WITH BGE retrieval prefix
    query_vecs = embeddings.embed_texts(["certificates"], "BAAI/bge-small-en-v1.5", is_query=True)
    assert len(query_vecs) == 1
    assert captured_inputs[1] == [f"{embeddings.BGE_QUERY_PREFIX}certificates"]


def test_embed_texts_skips_bge_prefix_for_non_bge_models(monkeypatch):
    captured_inputs = []

    class FakeModel:
        def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
            captured_inputs.append(list(texts))
            return np.ones((len(texts), 4), dtype=np.float32)

    monkeypatch.setitem(embeddings._MODEL_CACHE, "sentence-transformers/all-MiniLM-L6-v2", FakeModel())

    embeddings.embed_texts(["certificates"], "sentence-transformers/all-MiniLM-L6-v2", is_query=True)
    assert captured_inputs[0] == ["certificates"]


def test_tokenize_for_bm25_normalizes_plurals_and_punctuation():
    assert embeddings.tokenize_for_bm25("") == []
    assert embeddings.tokenize_for_bm25("   \n\t ") == []

    # Singular and plural produce identical tokens
    singular = embeddings.tokenize_for_bm25("AWS Cloud Certificate!")
    plural = embeddings.tokenize_for_bm25("AWS Cloud Certificates")
    assert singular == ["aws", "cloud", "certificate"]
    assert plural == ["aws", "cloud", "certificate"]

    # '-ies' ending normalization ('policies' -> 'policy') and preserving '-ss' ('serverless')
    tokens = embeddings.tokenize_for_bm25("Serverless security policies")
    assert tokens == ["serverless", "security", "policy"]
