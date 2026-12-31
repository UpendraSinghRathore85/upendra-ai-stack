# DocuSense AI

![DocuSense AI overview: local ingestion, hybrid search, and privacy](./assets/docusense-image.jpg)

**DocuSense AI** is a local-first semantic search and retrieval engine that turns your personal files into an instantly searchable private knowledge base:

* **Multi-Format File Support:** Indexes **PDFs**, **saved HTML web pages**, **Markdown/text notes**, and **scanned training certificate images (`.png`, `.jpg`)** in one unified library.
* **Built-In OCR & Smart Text Cleanup:** Uses **Optical Character Recognition (OCR)** and automatic post-OCR normalization to extract and repair text trapped inside images and scanned PDFs.
* **Hybrid Meaning + Keyword Search:** Lets you search certificates, screenshots, and documents by **intent and meaning** or **exact/plural keywords**—not just filenames.
* **Local processing:** Document parsing, OCR, embeddings, retrieval, and reranking run on your machine; document contents are not sent to a hosted inference service. Initial setup and uncached model downloads require internet access.



---

## 🎯 The Problem It Solves

Finding a specific detail on your computer is frustrating when your files are scattered across different formats:

* **Regular Search Only Finds Exact Words:** Standard search (`Ctrl + F`) only works if you type the exact words inside a file. If you search for *"cloud certificate"*, it won't find a file that says *"AWS Cloud Practitioner"*—even though that's what you meant.
* **Your Files Are in Different Formats:** Your notes and certificates are spread across PDFs, saved web pages, text notes, and photos or screenshots. Regular search can't read words inside an image, forcing you to open files one by one.
* **Online AI Tools Share Your Private Files:** Uploading personal certificates, IDs, or private notes to online AI apps sends your documents to someone else's servers.

**How DocuSense AI Helps:**
DocuSense AI works like a search engine on your own computer. It reads words inside photos and scanned documents and can retrieve passages by meaning as well as keywords. Your indexed documents, OCR, and search stay local; the application does not upload documents to a hosted inference service. On first use, selected model weights may be downloaded from Hugging Face. After dependencies and the required model assets are available locally, the app can run offline.


---

## 🧠 Approach & Design Principles

1. **Multi-Format Document Ingestion:** Normalizing heterogeneous files (PDF, HTML, Image OCR, Markdown) into clean, overlapping sliding-window chunks (`400` chars, `50` overlap) with structured metadata.
2. **Swappable Embedding Models & Isolated Collections:** Comparing different Bi-Encoder models (`BGE-Small`, `MiniLM-L6`, `BGE-Base`) by routing each model to its own dedicated ChromaDB collection (`vault_<model_name>`) so vector dimensions never collide.
3. **Hybrid Retrieval (Recall + Precision):** Combines dense cosine search and sparse BM25 keyword search with Reciprocal Rank Fusion (RRF), then optionally applies Stage-2 Cross-Encoder reranking (`ms-marco-MiniLM` / `bge-reranker-base`) and reports rank shifts.
4. **Clean Modular Design:** Enforcing single-responsibility modules in `src/` paired with isolated per-module `pytest` unit tests.

---

## 🖥️ Application Preview

The primary interface is the local Gradio app in `app.py`. It separates finding information from maintaining the indexed library:

![DocuSense.ai search screen with the How it works sidebar](docs/screenshots/search-library-sidebar.png)

![DocuSense.ai file management screen with the How it works sidebar](docs/screenshots/add-manage-files-sidebar.png)

The search experience includes natural-language examples, file-type filters, result-count controls, ranked result cards, and matched image previews. The library screen handles uploads, model selection, confidence filtering, and collection management.

| UI area | Purpose |
| --- | --- |
| **How it works sidebar** | Gives a short add → index → search walkthrough and model-selection tips. |
| **Search your library** | Ask a question, use an example prompt, filter by file type, and choose the number of results. |
| **Result cards** | Read the matching excerpt, source, page/location, match score, and any rerank promotion. |
| **Matched image previews** | View indexed image files that contributed a matching OCR result. |
| **Add & manage files** | Upload files or a folder, select the embedding/reranker models, and review indexing status. |

This guide covers the Gradio app (`app.py`). `streamlit_app.py` is a separate BGE comparison interface with its own `chroma_vault/` data.

---

## 🏗️ 5-Layer System Architecture

```mermaid
flowchart LR
    U[User]
    subgraph L1["Layer 1 · Presentation"]
        UI[Gradio UI<br/>app.py]
        GALLERY[Local image gallery]
    end
    subgraph L2["Layer 2 · Ingestion"]
        ING[src/ingest.py<br/>extract, normalize, chunk]
    end
    subgraph L3["Layer 3 · Embedding and tokenization"]
        EMB[SentenceTransformer<br/>src/embeddings.py]
        TOK[BM25 tokenization]
    end
    subgraph L4["Layer 4 · Persistence"]
        ADD[add_records<br/>src/vector_store.py]
        DB[(ChromaDB<br/>model-specific collections)]
        BM25[(In-memory BM25 index)]
    end
    subgraph L5["Layer 5 · Hybrid retrieval and reranking"]
        SEARCH[search_vault<br/>src/vector_store.py]
        DENSE[Dense cosine search]
        SPARSE[Sparse BM25 search]
        RRF[Reciprocal Rank Fusion]
        GATE{Reranking enabled?}
        RERANK[Cross-Encoder<br/>src/reranker.py]
        TOP[Top-k results]
    end

    U --> UI
    UI -->|PDF, HTML, image, TXT, MD| ING
    ING -->|text chunks and metadata| ADD
    ADD --> EMB
    EMB -->|normalized vectors| DB
    DB -.->|corpus for BM25 rebuild| TOK
    TOK -->|tokenized corpus| BM25

    UI -->|question and filters| SEARCH
    SEARCH -->|BGE-prefixed query vector| DENSE
    DENSE --> DB
    SEARCH --> TOK
    TOK -->|normalized query tokens| SPARSE
    SPARSE --> BM25
    DENSE --> RRF
    SPARSE --> RRF
    RRF --> GATE
    GATE -->|Yes| RERANK
    GATE -->|No| TOP
    RERANK --> TOP
    TOP --> UI
    DB -->|image paths in metadata| GALLERY
```

### Components

| Component | Responsibility |
| --- | --- |
| `app.py` | Gradio interface, upload/search controls, result cards, and image gallery |
| `src/config.py` | Embedding/reranker model options, chunk sizing, and local storage paths |
| `src/ingest.py` | PDF, HTML, image, and text extraction; OCR cleanup and chunking |
| `src/embeddings.py` | Cached dense models, BGE query prefixing, and BM25 token normalization |
| `src/vector_store.py` | Per-model ChromaDB collections, BM25 cache, dense/sparse retrieval, and RRF fusion |
| `src/reranker.py` | Optional cross-encoder scoring and short-query score blending |
| `tests/` | Unit tests for configuration, ingestion, embeddings, retrieval, reranking, and UI handlers |

### Result cards

Each result card shows its rank, source file, file type, document location, match score, and matching text excerpt. When reranking changes a result's position, the card notes its original rank. Matched images are shown separately in the local preview gallery.

### Workflow

#### Index documents

```mermaid
sequenceDiagram
    actor User
    participant UI as Gradio UI
    participant Ingest as src/ingest.py
    participant Store as src/vector_store.py
    participant Embed as src/embeddings.py
    participant DB as ChromaDB
    participant BM25 as In-memory BM25

    User->>UI: Select files/folder and embedding model
    UI->>Ingest: Parse files, OCR where needed, normalize and chunk
    Ingest-->>UI: Text chunks and source metadata
    UI->>Store: add_records(chunks, model)
    Store->>Embed: Encode document chunks
    Embed-->>Store: Normalized vectors
    Store->>DB: Upsert chunks, vectors, metadata
    Store->>DB: Remove stale chunks for re-indexed sources
    Store->>BM25: Rebuild lexical index from collection
    Store-->>UI: Index summary and collection count
```

#### Search the library

```mermaid
sequenceDiagram
    actor User
    participant UI as Gradio UI
    participant Store as src/vector_store.py
    participant Embed as src/embeddings.py
    participant DB as ChromaDB
    participant BM25 as In-memory BM25
    participant Rerank as Optional Cross-Encoder

    User->>UI: Ask question, choose filters and result count
    UI->>Store: search_vault(query, model, filter, top_k)
    Store->>Embed: Encode query (BGE instruction prefix when applicable)
    Embed-->>Store: Normalized query vector
    Store->>DB: Dense cosine retrieval
    Store->>BM25: Sparse lexical retrieval
    DB-->>Store: Dense candidates
    BM25-->>Store: Keyword candidates
    Store->>Store: Fuse ranks with RRF
    opt Reranking is enabled
        Store->>Rerank: Score query/candidate pairs
        Rerank-->>Store: Reranked candidates and match scores
    end
    Store-->>UI: Top results and latency
    UI-->>User: Result cards and matching image previews
```

---

## 📂 Project Structure

```text
docusense-ai/
├── .gitignore                           # Excludes local databases, images, and caches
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
│       ├── search-library-sidebar.png
│       ├── add-manage-files.png
│       └── add-manage-files-sidebar.png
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
├── chroma_vault/                        # Separate Streamlit comparison-app database (generated)
├── docusense_db/                        # Persistent ChromaDB collections (generated)
├── vault_images/                        # Local copies of indexed image files (generated)
├── app.py                               # Gradio 6 local web interface
├── streamlit_app.py                     # Separate Streamlit BGE comparison interface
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

The left **How it works** panel summarizes the workflow. Use **Add & manage files** to index documents, then **Search your library** to ask questions over the selected model's collection.

### Sample input

The app accepts PDFs, saved HTML pages, Markdown/text notes, and scanned images. For a quick text example, save this as `cloud-training.txt`, index it, then search with the question shown:

```text
Completed the AWS Cloud Practitioner course in 2024.
```

```text
Search: Which cloud certification did I complete?
```

This example demonstrates a query whose wording differs from the indexed passage; actual results depend on the selected models and retrieval settings. For image or scanned-PDF inputs, use a clear image with legible text; OCR quality depends on scan clarity.

### Add documents to your library

Open **📚 Add & manage files**. Choose **Multiple Files** to browse or drag in documents, or choose **Entire Folder** to select a folder. Supported formats are PDF, HTML (`.html`/`.htm`), Markdown (`.md`), text (`.txt`), and images (`.png`, `.jpg`, `.jpeg`).

Click **Add files to my library** and follow the **Indexing status** message. The app extracts text, splits it into searchable chunks, and indexes those chunks in the local library. Images are OCR-scanned; matched image files can appear in the search preview gallery.

### Search your library

Open **🔎 Search your library**, type a question in natural language, then click **Search my library** or press Enter. The **Try asking** examples can populate a sample question. Use **Search in** to restrict results by file type and **Number of results** to adjust how many matches are shown.

Each result shows its source file, type, location, match score, and a relevant text excerpt. If reranking changes its position, the card shows the original rank. Matched images appear in the preview gallery. Match scores are relevance indicators, not calibrated probabilities.

### Adjust search quality

In **📚 Add & manage files → Search quality**:

- **Embedding model** selects the vector model and its separate library. A newly selected model has its own collection, so index your files into it before searching.
- **Result ranking** chooses a reranker, or **None (Vector Search Only)** to skip reranking.
- **Minimum match confidence** hides results below the selected score. Lower it to show more possible matches; raise it to hide weaker ones.

If a search returns no matches, confirm the selected embedding model has indexed files, set **Search in** to **All**, try a more descriptive question, or lower the minimum match confidence.

### Clear a library

**Clear library** deletes the indexed chunks from the collection for the currently selected embedding model. It does not delete the original files from your computer, copied image previews in `vault_images/`, or collections belonging to other embedding models.

### Privacy and offline use

Document parsing, OCR, embeddings, search, and reranking run locally. The app binds to `127.0.0.1` with Gradio sharing disabled; document contents are not sent to a hosted inference service. On first use, selected embedding or reranker weights may need to download from Hugging Face and are cached under `%USERPROFILE%\.cache\huggingface\hub`. Install dependencies and make required model assets available before going offline; after that, local indexing and search do not require internet access.

---

## 🧰 Technical Guide

### Ingestion and chunk records

`process_file()` in `src/ingest.py` extracts text from supported files, normalizes OCR output where applicable, and splits text into `400`-character chunks with `50` characters of overlap. Each chunk has source, file type, location, and optional image-path metadata. PDFs use PyMuPDF text extraction and fall back to RapidOCR for pages without selectable text. HTML parsing removes script, style, navigation, and footer tags. Image files are OCR-scanned and copied to `vault_images/` for the results gallery.

### Dense and lexical retrieval

The selected SentenceTransformer model maps document chunks and the query to normalized dense vectors. BGE-family queries receive the retrieval instruction prefix; indexed document chunks are not prefixed. Each embedding model uses a separate ChromaDB collection in `docusense_db/`.

`src/vector_store.py` also maintains an in-memory BM25 index over the collection's text. Search retrieves dense cosine candidates and sparse BM25 candidates, applies the selected file-type filter, and merges rankings with Reciprocal Rank Fusion (RRF, `k=60`). The BM25 tokenizer lowercases tokens and normalizes common plural endings; it is not a full linguistic stemmer. The candidate pool grows with the requested result count and is capped by the number of indexed chunks.

For a document `d`, RRF adds a rank-based contribution from each candidate list (`dense` and `BM25`):

```text
RRF(d) = Σ 1 / (60 + rank_r(d)), for each retrieval list r
```

This fuses dense and BM25 rankings without directly comparing their different raw score scales.

### Reranking and score interpretation

When enabled, `src/reranker.py` scores `(query, chunk)` pairs with a Cross-Encoder, applies a sigmoid to its logits, and sorts the candidates. For queries of one or two words, it blends the reranker score with the Stage-1 score (60% / 40%) when a Stage-1 score is available. If reranking is set to **None**, the app returns Stage-1 ordering and scores instead.

The displayed match score is a ranking aid, not a calibrated probability. Its source depends on the selected retrieval and reranking path, so compare scores within a search rather than treating them as universal confidence values.

### Storage and model behavior

- Available embedding models are BGE Small (`BAAI/bge-small-en-v1.5`, 384 dimensions), MiniLM L6 (`sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions), and BGE Base (`BAAI/bge-base-en-v1.5`, 768 dimensions). Each model writes to its own ChromaDB collection.
- Reranking can be disabled or use MS-MARCO MiniLM or BGE Reranker Base.
- ChromaDB persists chunk text, vectors, and metadata in `docusense_db/`.
- The BM25 index is cached in memory and can be rebuilt from the persisted ChromaDB documents.
- SentenceTransformer and Cross-Encoder models are loaded lazily and cached in process memory. Missing weights may be downloaded on first use.
- Storage paths are relative to the app's working directory; start the app from `docusense-ai/` to use the documented `docusense_db/` and `vault_images/` locations.
- **Clear library** removes records from the selected embedding model's collection, but leaves source files and image copies in `vault_images/` untouched.

### Test the components

Run the test suite from `docusense-ai/`:

```powershell
python -m pytest -v
```

Tests cover configuration, file parsing and OCR, embedding behavior, ChromaDB isolation and hybrid search, reranking, and Gradio handlers. Temporary databases and mocks isolate tests from production data and model downloads where appropriate.

### Performance and relevance metrics

The app reports vector-store indexing time and search-pipeline latency at runtime. Indexing time covers embedding, database writes, and the BM25 refresh, but not file parsing or OCR; search latency includes the optional reranking step. These are machine-, model-, and collection-dependent observations, not benchmark results. No standardized retrieval-relevance score or fixed latency benchmark is currently published; displayed match scores are ranking aids, not calibrated probabilities.

---

## ⚠️ Limitations

- Search can only find information that was successfully extracted and indexed; OCR quality depends on image and scan clarity.
- BM25 normalization handles common plural endings, not full stemming or every language.
- Match scores are not calibrated probabilities and should not be compared across different retrieval/model settings.
- Model weights may need an initial download before offline use.

---

## 🛠️ Tech Stack
* **Language:** Python 3.10+
* **Frontend:** Gradio 6 primary interface (`127.0.0.1`, `share=False`, analytics disabled); separate Streamlit comparison interface
* **Vector Database:** ChromaDB (Persistent HNSW Cosine Collections)
* **Embedding & Reranking Models:** `sentence-transformers` (`BGE-Small`, `MiniLM-L6`, `BGE-Base`, `MS-MARCO MiniLM`, `BGE-Reranker`)
* **Hybrid Retrieval:** Dense cosine search, `rank-bm25`, and Reciprocal Rank Fusion
* **Document & Vision Parsing:** `PyMuPDF`, `BeautifulSoup4`, `RapidOCR` (`onnxruntime`), `wordsegment`
* **Testing:** `pytest`
