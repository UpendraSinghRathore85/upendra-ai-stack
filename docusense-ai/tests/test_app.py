"""Fast unit tests for the two-tab Gradio UI handlers in app.py."""

from types import SimpleNamespace
from unittest.mock import MagicMock
import gradio as gr
import app
from src.config import EMBED_MODELS, RERANK_MODELS

EMBED_LABEL = list(EMBED_MODELS.keys())[0]
RERANK_LABEL = list(RERANK_MODELS.keys())[1]


def test_handle_indexing_empty_files(monkeypatch):
    monkeypatch.setattr(app, "get_collection_stats", lambda _: "📦 Collection: **0** indexed chunks")
    status, stats = app.handle_indexing(None, EMBED_LABEL)
    assert "⚠️ Please upload at least one supported file" in status
    assert "0" in stats


def test_handle_indexing_deduplicates_skips_unsupported_and_summarizes(monkeypatch):
    fake_files = [
        SimpleNamespace(name="/tmp/guide.pdf"),
        SimpleNamespace(name="/tmp/guide.pdf"),
        SimpleNamespace(name="/tmp/ignored.exe"),
    ]
    monkeypatch.setattr(
        app,
        "process_file",
        lambda path: [{"id": "1"}, {"id": "2"}] if path.endswith(".pdf") else [],
    )
    monkeypatch.setattr(app, "add_records", lambda recs, model_id: (len(recs), 12.5))
    monkeypatch.setattr(app, "get_collection_stats", lambda _: "📦 Collection: **2** indexed chunks")

    status, stats = app.handle_indexing(fake_files, EMBED_LABEL)
    assert "✅ Indexed 1 file(s) (2 chunks)" in status
    assert "guide.pdf (2 chunks)" in status
    assert "ignored.exe" not in status
    assert "2" in stats


def test_handle_clear_collection(monkeypatch):
    mock_col = MagicMock()
    mock_col.get.return_value = {"ids": ["id1", "id2"]}
    monkeypatch.setattr(app, "get_collection_for_model", lambda _: mock_col)
    monkeypatch.setattr(app, "get_collection_stats", lambda _: "📦 Collection: **0** indexed chunks")

    status, stats, html_out, gallery_update = app.handle_clear_collection(EMBED_LABEL)
    mock_col.delete.assert_called_once_with(ids=["id1", "id2"])
    assert "Cleared" in status
    assert "Vault cleared" in html_out
    assert gallery_update["value"] == []
    assert gallery_update["visible"] is False


def test_handle_search_blank_query():
    html_out, gallery_update = app.handle_search("   ", EMBED_LABEL, RERANK_LABEL, "All", 3, min_score=15.0)
    assert "⚠️ Type a question" in html_out
    assert gallery_update["value"] == []
    assert gallery_update["visible"] is False


def test_handle_search_filters_out_low_confidence_results(monkeypatch):
    mock_output = {
        "latency_ms": 18.0,
        "results": [
            {
                "text": "Unrelated tax checklist.",
                "initial_rank": 1,
                "final_score": 0.0,
                "metadata": {
                    "source": "finance.md",
                    "file_type": "Text/Markdown",
                    "location": "Document",
                    "image_path": "",
                },
            }
        ],
    }
    monkeypatch.setattr(app, "search_vault", lambda **kwargs: mock_output)

    html_out, gallery_update = app.handle_search("my projects in 2025", EMBED_LABEL, RERANK_LABEL, "All", 3, min_score=15.0)
    assert "No relevant matches found above 15% confidence" in html_out
    assert gallery_update["value"] == []
    assert gallery_update["visible"] is False


def test_handle_search_renders_cards_rank_promotion_and_gallery(tmp_path, monkeypatch):
    cert_file = tmp_path / "aws_cert.png"
    cert_file.write_bytes(b"fake_png_bytes")

    mock_search_output = {
        "latency_ms": 42.3,
        "results": [
            {
                "text": "Completed AWS Cloud Practitioner in 2026.",
                "initial_rank": 3,
                "final_score": 94.5,
                "metadata": {
                    "source": "aws_cert.png",
                    "file_type": "Certificate Image",
                    "location": "OCR Scan",
                    "image_path": str(cert_file),
                },
            }
        ],
    }
    monkeypatch.setattr(app, "search_vault", lambda **kwargs: mock_search_output)

    html_out, gallery_update = app.handle_search("AWS training", EMBED_LABEL, RERANK_LABEL, "All", 3, min_score=15.0)
    assert "result-card" in html_out
    assert "aws_cert.png" in html_out
    assert "94.5%" in html_out
    assert "Promoted from #3" in html_out
    assert gallery_update["value"] == [(str(cert_file), "aws_cert.png")]
    assert gallery_update["visible"] is True


def test_build_ui_returns_gradio_blocks(monkeypatch):
    monkeypatch.setattr(app, "get_collection_stats", lambda _: "📦 Collection: **0** indexed chunks")
    demo = app.build_ui()
    assert isinstance(demo, gr.Blocks)
