import os
import pymupdf  # PyMuPDF
from PIL import Image, ImageDraw
import src.ingest as ingest
from src.ingest import chunk_text, normalize_ocr_text, process_file


# ==============================================================================
# Post-OCR Normalization Tests
# ==============================================================================

def test_normalize_ocr_text_fused_and_split_words():
    raw = "CERTIFICATEOFCOMPLETION Awarded to: Upendra Course: AWS Cloud Practitioner Se rverless Architecture"
    cleaned = normalize_ocr_text(raw)
    assert cleaned == (
        "CERTIFICATE OF COMPLETION Awarded to: Upendra Course: "
        "AWS Cloud Practitioner Serverless Architecture"
    )


def test_normalize_ocr_text_unicode_hyphens_and_camelcase():
    raw = "ﬁle architec-\nture for AWSCloud deployment"
    cleaned = normalize_ocr_text(raw)
    assert cleaned == "file architecture for AWS Cloud deployment"


def test_normalize_ocr_text_preserves_acronyms_and_handles_empty():
    assert normalize_ocr_text("") == ""
    assert normalize_ocr_text("   \n\t  ") == ""
    assert normalize_ocr_text("HTML CSS ONNX CPU OCR") == "HTML CSS ONNX CPU OCR"


# ==============================================================================
# Chunking & Multi-Format Ingestion Tests
# ==============================================================================

def test_chunk_text_overlap_and_whitespace():
    raw = "Python   is   great.\n\n" + ("Machine learning embeddings rock. " * 25)
    chunks = chunk_text(raw, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert "   " not in chunks[0]
    assert chunks[0][-20:] == chunks[1][:20]


def test_chunk_text_empty_and_whitespace():
    assert chunk_text("") == []
    assert chunk_text("   \n\t  ") == []


def test_process_html_strips_scripts_styles_and_nav(tmp_path):
    html_file = tmp_path / "notes.html"
    html_file.write_text(
        """
        <html>
          <head><style>.hidden{display:none;}</style></head>
          <body>
            <nav>Home | About | Contact</nav>
            <script>console.log("secret_js_noise");</script>
            <main><h1>Transformers</h1><p>Self-attention weighs token relevance.</p></main>
            <footer>Copyright 2026</footer>
          </body>
        </html>
        """,
        encoding="utf-8",
    )
    records = process_file(str(html_file))
    assert len(records) >= 1
    combined = " ".join(r["text"] for r in records)
    assert "Self-attention weighs token relevance." in combined
    assert "secret_js_noise" not in combined
    assert "Home | About" not in combined
    assert "Copyright 2026" not in combined
    assert records[0]["metadata"]["file_type"] == "HTML"
    assert records[0]["metadata"]["location"] == "Web Page"


def test_process_pdf_page_metadata(tmp_path):
    pdf_file = tmp_path / "guide.pdf"
    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "Regularization prevents neural network overfitting.")
    page2 = doc.new_page()
    page2.insert_text((72, 72), "Cosine similarity measures the angle between vectors.")
    doc.save(str(pdf_file))
    doc.close()

    records = process_file(str(pdf_file))
    assert len(records) == 2
    assert records[0]["metadata"]["file_type"] == "PDF"
    assert records[0]["metadata"]["location"] == "Page 1"
    assert "overfitting" in records[0]["text"]
    assert records[1]["metadata"]["location"] == "Page 2"
    assert "Cosine similarity" in records[1]["text"]


def test_process_markdown_and_text(tmp_path):
    md_file = tmp_path / "summary.md"
    md_file.write_text("# DocuSense\nOffline semantic search for personal notes.", encoding="utf-8")

    records = process_file(str(md_file))
    assert len(records) == 1
    assert records[0]["metadata"]["file_type"] == "Text/Markdown"
    assert records[0]["metadata"]["source"] == "summary.md"
    assert "Offline semantic search" in records[0]["text"]


def test_process_certificate_image_ocr(tmp_path, monkeypatch):
    # Redirect VAULT_IMAGES_DIR to tmp_path so production folders stay untouched
    temp_vault = tmp_path / "vault_images"
    temp_vault.mkdir()
    monkeypatch.setattr(ingest, "VAULT_IMAGES_DIR", str(temp_vault))

    cert_img = tmp_path / "aws_cert.png"
    img = Image.new("RGB", (700, 200), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((30, 80), "AWS CLOUD PRACTITIONER CERTIFICATE", fill="black")
    img.save(str(cert_img))

    records = process_file(str(cert_img))
    assert len(records) >= 1
    assert records[0]["metadata"]["file_type"] == "Certificate Image"
    assert records[0]["metadata"]["location"] == "OCR Scan"
    assert os.path.exists(records[0]["metadata"]["image_path"])
    assert "AWS" in records[0]["text"].upper()


def test_process_unsupported_extension_returns_empty(tmp_path):
    unknown_file = tmp_path / "archive.xyz"
    unknown_file.write_text("some random binary or unknown content", encoding="utf-8")
    assert process_file(str(unknown_file)) == []
