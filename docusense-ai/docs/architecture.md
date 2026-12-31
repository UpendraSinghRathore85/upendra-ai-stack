# DocuSense AI — System Architecture

## 1. High-Level 5-Layer Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ LAYER 1: Presentation Layer (app.py — Gradio 6 Local UI @ 127.0.0.1)    │
│ • Model Dropdowns • Multi-File Upload • Type Filter • Certificate Gallery│
└───────────────────┬─────────────────────────────────▲───────────────────┘
                    │ Upload Files                    │ Ranked Results + Images
                    ▼                                 │
┌───────────────────────────────────┐ ┌───────────────────────────────────┐
│ LAYER 2: Ingestion & Parsing      │ │ LAYER 5: Hybrid Retrieval &       │
│ (src/ingest.py)                   │ │          Stage-2 Reranking        │
│ • PDF  ──► PyMuPDF                │ │ (src/retriever.py + reranker.py)  │
│ • HTML ──► BeautifulSoup4         │ │ • Stage 1A: Dense (BGE Prefixed)  │
│ • IMG  ──► RapidOCR (ONNX CPU)    │ │ • Stage 1B: Sparse BM25 (Stemmed) │
│ • Post-OCR Normalization [NEW]    │ │ • Reciprocal Rank Fusion (RRF)    │
│   (NFKC + Regex + wordsegment)    │ │ • Stage 2: Cross-Encoder Scoring  │
│ • Sliding-Window Chunker (400/50) │ │ • Sigmoid Confidence (0–100%)     │
└───────────────────┬───────────────┘ └─────────────────▲─────────────────┘
                    │ Clean Text + Metadata             │ Stage-1 Candidates
                    ▼                                   │ (Dense + Sparse)
┌─────────────────────────────────────────────────────────────────────────┐
│ LAYER 3: Embedding & Lexical Indexing Layer (src/embeddings.py)         │
│ • Lazy-loaded & RAM-cached Bi-Encoders • L2-Normalized Dense Vectors    │
│ • Query Instruction Prefixing (BGE) • Tokenization & Stemming for BM25  │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ Vectors, Tokens & Metadata
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ LAYER 4: Persistence Layer (src/vector_store.py — ChromaDB + Disk)      │
│ • Per-Model ChromaDB Collections (./docusense_db) • Cosine HNSW Index   │
│ • Synced BM25Okapi Lexical Index • Local Thumbnails (./vault_images)    │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Layer-by-Layer Design & Key Upgrades

### Layer 1: Presentation Layer (`app.py`)
* **Local Web UI:** Runs via Gradio 6 on `127.0.0.1` with zero external network dependencies.
* **User Controls:** Model selector dropdowns, multi-file uploader, document-type filters (`PDF`, `HTML`, `Certificate Image`, `Text/Markdown`), confidence threshold slider, and a local certificate thumbnail gallery (`./vault_images`).

### Layer 2: Ingestion & Parsing (`src/ingest.py`)
* **Multi-Format Extraction:**
  * **PDF:** `PyMuPDF` (`fitz`) for selectable text, falling back to `RapidOCR` for scanned pages.
  * **HTML:** `BeautifulSoup4` for tag stripping (`<script>`, `<style>`, `<nav>`, `<footer>`) and clean text extraction.
  * **Images:** `RapidOCR` (ONNX CPU) for offline optical character recognition and thumbnail storage.
  * **Text/Markdown:** Direct UTF-8 ingestion for `.txt` and `.md` files.
* **Post-OCR Normalization (`normalize_ocr_text`):**
  * **Unicode & Hyphen Cleanup:** Applies `NFKC` normalization and rejoins words split across line breaks (`architec-\nture` → `architecture`).
  * **Case Boundary Splitting:** Separates `camelCase` (`cloudDeploy` → `cloud Deploy`) and `AcronymWord` (`AWSCloud` → `AWS Cloud`) joins.
  * **Split-Word Repair:** Merges broken word fragments (`Se rverless` → `Serverless`) validated via offline `wordsegment`.
  * **Fused Token Segmentation:** Splits merged all-caps strings (`CERTIFICATEOFCOMPLETION` → `CERTIFICATE OF COMPLETION`) while preserving short acronyms (`AWS`, `HTML`).
* **Chunking:** Sliding-window splitter (`400` characters per chunk, `50` characters overlap).

### Layer 3: Embedding & Lexical Indexing Layer (`src/embeddings.py`)
* **Dense Bi-Encoders:** Lazy-loaded and RAM-cached `SentenceTransformers` models (e.g., `BAAI/bge-small-en-v1.5`) outputting L2-normalized vectors.
* **Asymmetric Query Prefixing:** Prepends `"Represent this sentence for searching relevant passages: "` to user queries for BGE models to prevent single-word embedding drift while keeping indexed document chunks unprefixed.
* **Lexical Tokenization (`tokenize_for_bm25`):** Lowercases, strips punctuation, and normalizes basic plural suffixes (`certificates` → `certificate`) for sparse BM25 matching.

### Layer 4: Persistence Layer (`src/vector_store.py`)
* **ChromaDB (`./docusense_db`):** Stores per-model collections with Cosine HNSW indexing and chunk metadata.
* **Synced `BM25Okapi` Index:** Maintains an in-memory sparse lexical index synchronized with the active ChromaDB collection whenever documents are added or cleared.

### Layer 5: Hybrid Retrieval & Stage-2 Reranking (`src/retriever.py` + `src/reranker.py`)
To combine semantic understanding with exact keyword recall, Stage-1 retrieval uses a **four-part hybrid pipeline** before Stage-2 Cross-Encoder verification:

1. **Stage 1A — Dense Semantic Search (ChromaDB + BGE Prefix):** Captures conceptual meaning and synonyms (e.g., matching *"cloud computing training"* to an AWS certificate) using cosine similarity over prefixed query vectors.
2. **Stage 1B — Sparse Lexical Search (BM25 + Stemming):** Rewards exact keyword overlaps, rare credential IDs (`AWS-CP-9921`), and singular/plural word roots (`certificates` → `certificate`).
3. **Reciprocal Rank Fusion (RRF):** Combines the incompatible score scales of Dense Cosine Similarity (`0.0–1.0`) and unbounded BM25 scores by fusing their rank positions:
   \[\text{RRF}(d) = \frac{1}{60 + \text{rank}_{\text{dense}}(d)} + \frac{1}{60 + \text{rank}_{\text{sparse}}(d)}\]
   Documents ranking well in both lists receive a combined boost, advancing the top 15 candidates without fragile hard-coded cosine cutoffs.
4. **Stage 2 — Cross-Encoder Reranking (`src/reranker.py`):** Evaluates `(query, chunk)` pairs jointly and applies a Sigmoid function to produce calibrated `0–100%` confidence scores for the Gradio UI.

| Search Component | Best At Catching | Weak At Catching | Role in DocuSense AI |
| :--- | :--- | :--- | :--- |
| **Dense + BGE Prefix** | Synonyms, concepts, natural questions | Exact IDs, acronyms, single plural nouns | Stage 1A semantic candidate generation |
| **BM25 (Sparse)** | Exact keywords, credential IDs, singular/plural roots | Synonyms when wording differs completely | Stage 1B exact & stemmed keyword recall |
| **RRF Fusion** | **Both**—promotes documents strong in either or both | N/A | Score-scale-agnostic rank merger (Top 15) |
| **Cross-Encoder** | Deep token-level query-passage relevance | Too slow to run across an entire vault | Stage 2 final precision scoring (`0–100%`) |

---

## 3. Repository Structure

```text
docusense-ai/
├── app.py                  # Layer 1: Gradio 6 local UI
├── src/
│   ├── config.py           # Shared paths, model names, and chunking constants
│   ├── ingest.py           # Layer 2: Parsers, RapidOCR, Post-OCR normalization, chunking
│   ├── embeddings.py       # Layer 3: Bi-encoder cache, BGE query prefixing, BM25 tokenizer
│   ├── vector_store.py     # Layer 4: ChromaDB collections + synced BM25Okapi index
│   ├── retriever.py        # Layer 5 (Stage 1): Hybrid dense + sparse search with RRF
│   └── reranker.py         # Layer 5 (Stage 2): Cross-Encoder scoring + Sigmoid confidence
├── tests/                  # Pytest unit tests for ingestion, retrieval, and UI
└── docs/
    ├── ARCHITECTURE.md     # System architecture overview (this document)
    ├── DESIGN.md           # Low-level component & data-flow design
    └── LEARNINGS.md        # RAG debugging & retrieval tuning notes
```
