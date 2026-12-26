"""Unit tests for isolated ChromaDB collections, stale chunk cleanup, and two-stage retrieval."""

import chromadb
import pytest
import src.vector_store as vs

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@pytest.fixture
def isolated_chroma(tmp_path, monkeypatch):
    """Redirects ChromaDB to a temporary directory for clean, repeatable tests."""
    temp_client = chromadb.PersistentClient(path=str(tmp_path / "test_chroma_db"))
    monkeypatch.setattr(vs, "chroma_client", temp_client)
    return temp_client


def test_collection_isolation_per_model(isolated_chroma):
    col_a = vs.get_collection_for_model("BAAI/bge-small-en-v1.5")
    col_b = vs.get_collection_for_model("BAAI/bge-base-en-v1.5")
    assert col_a.name != col_b.name
    assert col_a.name.startswith("vault_")


def test_empty_store_and_blank_query_return_empty(isolated_chroma):
    assert vs.search_vault("cloud certification", embed_model_id=MODEL_ID)["results"] == []
    assert vs.search_vault("   ", embed_model_id=MODEL_ID)["results"] == []


def test_add_records_empty_list_returns_zero(isolated_chroma):
    added, elapsed = vs.add_records([], embed_model_id=MODEL_ID)
    assert added == 0
    assert elapsed == 0.0


def test_reindexing_removes_stale_chunks_for_same_source(isolated_chroma):
    # Initial file version has 2 chunks (c0, c1) and another source has 1 chunk.
    initial_records = [
        {
            "id": "notes.pdf_p1_c0",
            "text": "First paragraph of original notes.",
            "metadata": {"source": "notes.pdf", "file_type": "PDF", "location": "Page 1", "image_path": ""},
        },
        {
            "id": "notes.pdf_p1_c1",
            "text": "Second paragraph that gets deleted later.",
            "metadata": {"source": "notes.pdf", "file_type": "PDF", "location": "Page 1", "image_path": ""},
        },
        {
            "id": "other.pdf_p1_c0",
            "text": "Independent notes must remain in the collection.",
            "metadata": {
                "source": "other.pdf",
                "file_type": "PDF",
                "location": "Page 1",
                "image_path": "",
            },
        },
    ]
    vs.add_records(initial_records, embed_model_id=MODEL_ID)
    col = vs.get_collection_for_model(MODEL_ID)
    assert col.count() == 3

    # Updated shorter file version has only 1 chunk (c0)
    updated_records = [
        {
            "id": "notes.pdf_p1_c0",
            "text": "Updated single-paragraph notes.",
            "metadata": {"source": "notes.pdf", "file_type": "PDF", "location": "Page 1", "image_path": ""},
        }
    ]
    vs.add_records(updated_records, embed_model_id=MODEL_ID)

    # Stale chunk c1 must be gone, while the other source remains.
    assert col.count() == 2
    stored = col.get()
    assert dict(zip(stored["ids"], stored["documents"])) == {
        "notes.pdf_p1_c0": "Updated single-paragraph notes.",
        "other.pdf_p1_c0": "Independent notes must remain in the collection.",
    }


def test_cosine_ranking_filtering_and_reranking(isolated_chroma):
    sample_records = [
        {
            "id": "doc1_c0",
            "text": "Awarded AWS Cloud Practitioner Certificate in October 2026.",
            "metadata": {
                "source": "aws_cert.png",
                "file_type": "Certificate Image",
                "location": "OCR Scan",
                "image_path": "",
            },
        },
        {
            "id": "doc2_c0",
            "text": "Dropout and L2 weight decay prevent overfitting in deep learning.",
            "metadata": {
                "source": "ml_notes.pdf",
                "file_type": "PDF",
                "location": "Page 3",
                "image_path": "",
            },
        },
        {
            "id": "doc3_c0",
            "text": "Self-attention mechanisms weigh token importance in Transformers.",
            "metadata": {
                "source": "attention.html",
                "file_type": "HTML",
                "location": "Web Page",
                "image_path": "",
            },
        },
    ]

    added, elapsed_ms = vs.add_records(sample_records, embed_model_id=MODEL_ID)
    assert added == 3
    assert elapsed_ms > 0.0
    assert "3" in vs.get_collection_stats(MODEL_ID)

    # 1. Stage-1 + Stage-2 semantic retrieval
    out = vs.search_vault(
        query="When did I earn my cloud credential?",
        embed_model_id=MODEL_ID,
        rerank_model_id=RERANK_ID,
        file_filter="All",
        top_k=2,
    )
    assert len(out["results"]) == 2
    assert out["results"][0]["metadata"]["source"] == "aws_cert.png"

    # 2. Metadata file_type filter
    filtered = vs.search_vault(
        query="cloud credential or deep learning",
        embed_model_id=MODEL_ID,
        rerank_model_id=None,
        file_filter="PDF",
        top_k=3,
    )
    assert len(filtered["results"]) == 1
    assert filtered["results"][0]["metadata"]["file_type"] == "PDF"
