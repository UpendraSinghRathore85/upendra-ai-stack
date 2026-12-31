import chromadb
import pytest
import src.vector_store as vs


@pytest.fixture
def isolated_vault(tmp_path, monkeypatch):
    """Creates an isolated ChromaDB PersistentClient in tmp_path and mocks embeddings/reranker."""
    client = chromadb.PersistentClient(path=str(tmp_path / "test_chroma"))
    monkeypatch.setattr(vs, "chroma_client", client)
    vs._BM25_CACHE.clear()

    # Deterministic 4-D embeddings based on simple keyword presence
    def fake_embed_texts(texts, embed_model_id, is_query=False):
        vectors = []
        for t in texts:
            low = t.lower()
            v = [
                1.0 if "aws" in low or "cloud" in low else 0.1,
                1.0 if "certificate" in low else 0.1,
                1.0 if "python" in low or "transformer" in low else 0.1,
                0.2,
            ]
            vectors.append(v)
        return vectors

    monkeypatch.setattr(vs, "embed_texts", fake_embed_texts)

    # Passthrough reranker that preserves Stage-1 candidate ordering
    def fake_rerank(query, candidates, rerank_model_id=None):
        return candidates

    monkeypatch.setattr(vs, "rerank_candidates", fake_rerank)
    return client


def test_add_records_upserts_removes_stale_chunks_and_syncs_bm25(isolated_vault):
    model_id = "BAAI/bge-small-en-v1.5"
    initial_records = [
        {
            "id": "cert.png_c0",
            "text": "CERTIFICATE OF COMPLETION AWS Cloud Practitioner",
            "metadata": {"source": "cert.png", "file_type": "Certificate Image", "location": "OCR Scan", "image_path": ""},
        },
        {
            "id": "cert.png_c1",
            "text": "Old stale chunk that should be removed on re-index",
            "metadata": {"source": "cert.png", "file_type": "Certificate Image", "location": "OCR Scan", "image_path": ""},
        },
    ]

    count, elapsed = vs.add_records(initial_records, model_id)
    assert count == 2
    assert elapsed >= 0.0
    assert "2" in vs.get_collection_stats(model_id)

    # Re-ingest same source with only 1 chunk -> stale chunk c1 must be deleted
    updated_records = [initial_records[0]]
    vs.add_records(updated_records, model_id)
    assert "1" in vs.get_collection_stats(model_id)

    col = vs.get_collection_for_model(model_id)
    assert vs._BM25_CACHE[col.name]["ids"] == ["cert.png_c0"]


def test_hybrid_search_singular_and_plural_parity(isolated_vault):
    model_id = "BAAI/bge-small-en-v1.5"
    records = [
        {
            "id": "aws_cert.png_c0",
            "text": "CERTIFICATE OF COMPLETION Awarded to Upendra Course AWS Cloud Practitioner",
            "metadata": {"source": "aws_cert.png", "file_type": "Certificate Image", "location": "OCR Scan", "image_path": ""},
        },
        {
            "id": "notes.md_c0",
            "text": "Python transformer attention mechanisms and neural networks",
            "metadata": {"source": "notes.md", "file_type": "Text/Markdown", "location": "Document", "image_path": ""},
        },
    ]
    vs.add_records(records, model_id)

    res_singular = vs.search_vault("certificate", embed_model_id=model_id, top_k=2)
    res_plural = vs.search_vault("certificates", embed_model_id=model_id, top_k=2)

    assert len(res_singular["results"]) >= 1
    assert len(res_plural["results"]) >= 1
    assert res_singular["results"][0]["metadata"]["source"] == "aws_cert.png"
    assert res_plural["results"][0]["metadata"]["source"] == "aws_cert.png"


def test_search_vault_file_type_filtering(isolated_vault):
    model_id = "BAAI/bge-small-en-v1.5"
    records = [
        {
            "id": "aws_cert.png_c0",
            "text": "AWS Cloud Certificate",
            "metadata": {"source": "aws_cert.png", "file_type": "Certificate Image", "location": "OCR Scan", "image_path": ""},
        },
        {
            "id": "guide.pdf_p1_c0",
            "text": "AWS Cloud Architecture Guide",
            "metadata": {"source": "guide.pdf", "file_type": "PDF", "location": "Page 1", "image_path": ""},
        },
    ]
    vs.add_records(records, model_id)

    pdf_only = vs.search_vault("AWS Cloud", embed_model_id=model_id, file_filter="PDF", top_k=5)
    assert len(pdf_only["results"]) == 1
    assert pdf_only["results"][0]["metadata"]["file_type"] == "PDF"
    assert pdf_only["results"][0]["metadata"]["source"] == "guide.pdf"


def test_search_vault_empty_query_or_empty_collection(isolated_vault):
    model_id = "BAAI/bge-small-en-v1.5"
    assert vs.search_vault("certificates", embed_model_id=model_id) == {"results": [], "latency_ms": 0.0}
    assert vs.search_vault("   ", embed_model_id=model_id) == {"results": [], "latency_ms": 0.0}
