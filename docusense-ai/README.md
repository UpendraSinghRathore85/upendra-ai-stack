# 🔒 DocuSense AI
### 100% Local. Offline Intelligence for Your Personal Files.

**DocuSense AI** is an air-gapped, local-first semantic search and retrieval engine for personal files—including **PDFs, saved HTML web pages, Markdown/text notes, and scanned training certificate images**.

---

## 🎯 The Problem It Solves
* **Keyword Search Fails on Meaning (`Ctrl + F` Limitations):** Standard file search only matches exact words. Searching for *"cloud credential"* misses a certificate that says *"AWS Cloud Practitioner"* or notes discussing *"serverless infrastructure"*.
* **Fragmented File Formats:** Personal knowledge is scattered across PDF guides, saved web tutorials (`.html`), Markdown notes, and image-based training certificates (`.png`/`.jpg`) whose text is trapped inside pixels.
* **Cloud Privacy Risks:** Uploading sensitive certificates, personal notes, or internal manuals to cloud AI tools exposes private data to third-party servers.

**DocuSense AI solves all three** by running Computer Vision OCR, Dense Text Embeddings, and Cross-Encoder Reranking **100% locally on your CPU**—zero internet, zero API keys, zero data uploads.

---

## 🧠 Project Purpose (Engineering & Learning Goals)
Built as part of the **`upendra-ai-stack`** repository to master production-grade retrieval mechanics on top of **ChromaDB**:
1. **Multi-Format Document Ingestion:** Normalizing heterogeneous files (PDF, HTML, Image OCR, Markdown) into clean, overlapping sliding-window chunks (`400` chars, `50` overlap) with structured metadata.
2. **Swappable Embedding Models & Isolated Collections:** Comparing different Bi-Encoder models (`BGE-Small`, `MiniLM-L6`, `BGE-Base`) by routing each model to its own dedicated ChromaDB collection (`vault_<model_name>`) so vector dimensions never collide.
3. **Two-Stage Retrieval (Recall + Precision):** Combining fast Stage-1 cosine vector search with Stage-2 Cross-Encoder reranking (`ms-marco-MiniLM` / `bge-reranker-base`) and tracking rank shifts (`was #4 -> #1`).
4. **Clean Modular Design:** Enforcing single-responsibility modules in `src/` paired with isolated per-module `pytest` unit tests.

---

## 🏗️ 5-Layer System Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ LAYER 1: Presentation Layer (app.py — Gradio 6 Local UI @ 127.0.0.1)    │
│ • Model Dropdowns • Multi-File Upload • Type Filter • Certificate Gallery│
└───────────────────┬─────────────────────────────────▲───────────────────┘
                    │ Upload Files                    │ Ranked Results + Images
                    ▼                                 │
┌───────────────────────────────────┐ ┌───────────────────────────────────┐
│ LAYER 2: Ingestion & Parsing      │ │ LAYER 5: Stage-2 Reranking        │
│ (src/ingest.py)                   │ │ (src/reranker.py)                 │
│ • PDF  ──► PyMuPDF                │ │ • Cross-Encoder Pair Scoring      │
│ • HTML ──► BeautifulSoup4         │ │ • Sigmoid Confidence (0–100%)     │
│ • IMG  ──► RapidOCR (ONNX CPU)    │ └─────────────────▲─────────────────┘
│ • Sliding-Window Chunker (400/50) │                   │ Stage-1 Candidates
└───────────────────┬───────────────┘                   │
                    │ Clean Text + Metadata             │
                    ▼                                   │
┌─────────────────────────────────────────────────────────────────────────┐
│ LAYER 3: Embedding Layer (src/embeddings.py — SentenceTransformers)     │
│ • Lazy-loaded & RAM-cached Bi-Encoders • L2-Normalized Dense Vectors    │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ Vectors + Metadata
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ LAYER 4: Persistence Layer (src/vector_store.py — ChromaDB + Disk)      │
│ • Per-Model ChromaDB Collections (./docusense_db) • Cosine HNSW Index   │
│ • Local Certificate Thumbnails (./vault_images)                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 📂 Project Structure

```text
docusense-ai/
├── .github/
│   ├── copilot-instructions.md          # Architecture, venv & strict offline rules
│   └── instructions/
│       └── tests.instructions.md        # Pytest isolation & coverage standards
├── src/
│   ├── __init__.py
│   ├── config.py                        # Model pools, chunk sizes & local paths
│   ├── ingest.py                        # PDF, HTML, Certificate OCR & chunking
│   ├── embeddings.py                    # Bi-Encoder caching & vector encoding
│   ├── reranker.py                      # Cross-Encoder caching & sigmoid scoring
│   └── vector_store.py                  # Per-model ChromaDB collections & search
├── tests/
│   ├── __init__.py
│   ├── test_config.py                   # Config & parameter validation tests
│   ├── test_ingest.py                   # Parser, chunker & OCR unit tests
│   ├── test_embeddings.py               # Embedding caching & normalization tests
│   ├── test_reranker.py                 # Cross-Encoder & sigmoid scoring tests
│   └── test_vector_store.py             # Isolated ChromaDB & retrieval tests
├── data/                                # Local test files (gitignored)
├── app.py                               # Gradio 6 local web interface
├── requirements.txt                     # Pinned project dependencies
└── README.md
```

---

## 🚀 Setup & Usage Instructions

### 1. Activate Virtual Environment & Install Dependencies
From the `docusense-ai/` directory:

```powershell
..\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Run Unit Tests
Verify all 5 modules using `pytest` (runs completely isolated using temporary directories):

```powershell
pytest -v
```

### 3. Launch DocuSense AI
```powershell
python app.py
```
Open **`http://127.0.0.1:7860`** in your browser.

### 4. How to Use the App
1. **Select Models (Left Panel):** Pick an **Embedding Model** (each creates its own isolated ChromaDB collection) and a **Stage-2 Reranker**.
2. **Index Your Files:** Drag and drop `.pdf`, `.html`, `.md`, `.txt`, or certificate images (`.png`, `.jpg`) and click **Index into Selected Collection**.
3. **Search by Meaning (Right Panel):** Ask a natural-language question (e.g., *"When did I complete my cloud training?"*), optionally filter by file type, and view ranked citations alongside matched certificate previews.
4. **Run Strictly Offline:** After your first run caches model weights to `%USERPROFILE%\.cache\huggingface\hub`, you can turn off Wi-Fi completely and search 100% offline.

---

## 🛠️ Tech Stack
* **Language:** Python 3.10+
* **Frontend:** Gradio 6 (`127.0.0.1`, `share=False`, `analytics_enabled=False`)
* **Vector Database:** ChromaDB (Persistent HNSW Cosine Collections)
* **Embedding & Reranking Models:** `sentence-transformers` (`BGE-Small`, `MiniLM-L6`, `BGE-Base`, `MS-MARCO MiniLM`, `BGE-Reranker`)
* **Document & Vision Parsing:** `PyMuPDF`, `BeautifulSoup4`, `RapidOCR` (`onnxruntime`)
* **Testing:** `pytest`
