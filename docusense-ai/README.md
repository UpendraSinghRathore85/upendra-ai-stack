<p align="center">
  <img src="assets/docusense-logo.svg" alt="DocuSense.ai logo" width="96" height="96">
</p>
<h1 align="center">DocuSense.ai</h1>
<p align="center">
  <em>100% Local. Offline Intelligence for Your Personal Files.</em>
</p>

**DocuSense AI** is a local-first semantic search and retrieval engine for personal files—including **PDFs, saved HTML web pages, Markdown/text notes, and scanned training certificate images**. After its model weights are cached, it can run offline.

---

## 🎯 The Problem It Solves
* **Keyword Search Fails on Meaning (`Ctrl + F` Limitations):** Standard file search only matches exact words. Searching for *"cloud credential"* misses a certificate that says *"AWS Cloud Practitioner"* or notes discussing *"serverless infrastructure"*.
* **Fragmented File Formats:** Personal knowledge is scattered across PDF guides, saved web tutorials (`.html`), Markdown notes, and image-based training certificates (`.png`/`.jpg`) whose text is trapped inside pixels.
* **Cloud Privacy Risks:** Uploading sensitive certificates, personal notes, or internal manuals to cloud AI tools exposes private data to third-party servers.

**DocuSense AI solves all three** by running OCR, text embeddings, and optional cross-encoder reranking **locally on your computer**. It requires no API keys and does not upload your documents; internet access may be needed once to download model weights.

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
├── assets/
│   └── docusense-logo.svg               # DocuSense.ai brand mark
├── docs/
│   ├── LEARNINGS.md                     # Retrieval tuning notes
│   ├── architecture.md                  # Detailed architecture notes
│   └── screenshots/
│       ├── search-library.png
│       └── add-manage-files.png
├── src/
│   ├── __init__.py
│   ├── config.py                        # Model pools, chunk sizes & local paths
│   ├── ingest.py                        # PDF, HTML, Certificate OCR & chunking
│   ├── embeddings.py                    # Bi-Encoder caching & vector encoding
│   ├── reranker.py                      # Cross-Encoder caching & sigmoid scoring
│   └── vector_store.py                  # Per-model ChromaDB collections & search
├── tests/
│   ├── __init__.py
│   ├── test_app.py                      # Gradio UI handler tests
│   ├── test_config.py                   # Config & parameter validation tests
│   ├── test_ingest.py                   # Parser, chunker & OCR unit tests
│   ├── test_embeddings.py               # Embedding caching & normalization tests
│   ├── test_reranker.py                 # Cross-Encoder & sigmoid scoring tests
│   └── test_vector_store.py             # Isolated ChromaDB & retrieval tests
├── data/                                # Local test files (gitignored)
├── app.py                               # Gradio 6 local web interface
├── streamlit_app.py                     # Separate BGE comparison UI
├── requirements.txt                     # Project dependency version ranges
└── README.md
```

## 🚀 Get Started

From the `docusense-ai/` directory, activate the repository virtual environment and install dependencies:

```powershell
..\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the app:

```powershell
python app.py
```

Open **http://127.0.0.1:7860**. The app binds to your local machine and does not create a public share link.

Run the unit tests from the same directory with:

```powershell
python -m pytest -v
```

## 📖 User Manual

This guide covers the Gradio app started with `python app.py`.

### Add documents to your library

Open **📚 Add & manage files**. Choose **Multiple Files** to browse or drag in documents, or choose **Entire Folder** to select a folder. Supported formats are PDF, HTML (`.html`/`.htm`), Markdown (`.md`), text (`.txt`), and images (`.png`, `.jpg`, `.jpeg`).

Click **Add files to my library** and follow the **Indexing status** message. The app extracts text, splits it into searchable chunks, and indexes those chunks in the local library. Images are OCR-scanned; matched image files can appear in the search preview gallery.

![DocuSense.ai Add & manage files screen](docs/screenshots/add-manage-files.png)

### Search your library

Open **🔎 Search your library**, type a question in natural language, then click **Search my library** or press Enter. The **Try asking** examples can populate a sample question. Use **Search in** to restrict results by file type and **Number of results** to adjust how many matches are shown.

![DocuSense.ai Search your library screen](docs/screenshots/search-library.png)

Each result shows its source file, type, location, match score, and a relevant text excerpt. If an image file matched, its preview appears below the results.

### Adjust search quality

In **📚 Add & manage files → Search quality**:

- **Embedding model** selects the vector model and its separate library. A newly selected model has its own collection, so index your files into it before searching.
- **Result ranking** chooses a reranker, or **None (Vector Search Only)** to skip reranking.
- **Minimum match confidence** hides results below the selected score. Lower it to show more possible matches; raise it to hide weaker ones.

If a search returns no matches, confirm the selected embedding model has indexed files, set **Search in** to **All**, try a more descriptive question, or lower the minimum match confidence.

### Clear a library

**Clear library** deletes the indexed chunks from the collection for the currently selected embedding model. It does not delete the original files from your computer or clear collections belonging to other embedding models.

### Privacy and offline use

Document parsing, OCR, embeddings, search, and reranking run locally. On first use, selected model weights may need to download from Hugging Face and are cached under `%USERPROFILE%\.cache\huggingface\hub`. Once the required weights are cached, the app can be used without an internet connection.

---

## 🛠️ Tech Stack
* **Language:** Python 3.10+
* **Frontend:** Gradio 6 (`127.0.0.1`, `share=False`, `analytics_enabled=False`)
* **Vector Database:** ChromaDB (Persistent HNSW Cosine Collections)
* **Embedding & Reranking Models:** `sentence-transformers` (`BGE-Small`, `MiniLM-L6`, `BGE-Base`, `MS-MARCO MiniLM`, `BGE-Reranker`)
* **Document & Vision Parsing:** `PyMuPDF`, `BeautifulSoup4`, `RapidOCR` (`onnxruntime`)
* **Testing:** `pytest`
