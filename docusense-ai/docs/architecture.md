# DocuSense AI — System Architecture

## 1. High-Level 5-Layer Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ LAYER 1: Presentation Layer (app.py — Gradio 6 UI @ 127.0.0.1)          │
│ • Model Dropdowns • Multi-File Upload • Type Filter • Certificate Gallery│
└───────────────────┬─────────────────────────────────▲───────────────────┘
                    │ Upload Files                    │ Ranked Results + Images
                    ▼                                 │
┌───────────────────────────────────┐ ┌───────────────────────────────────┐
│ LAYER 2: Ingestion & Parsing      │ │ LAYER 5: Hybrid Retrieval &       │
│ (src/ingest.py)                   │ │          Stage-2 Reranking        │
│ • PDF  ──► PyMuPDF                │ │ (src/vector_store.py + reranker) │
│ • HTML ──► BeautifulSoup4         │ │ • Stage 1A: Dense (BGE Prefixed)  │
│ • IMG  ──► RapidOCR (ONNX CPU)    │ │ • Stage 1B: Sparse BM25 (plural)  │
│ • Post-OCR Normalization          │ │ • Reciprocal Rank Fusion (RRF)    │
│   (NFKC + Regex + wordsegment)    │ │ • Stage 2: Cross-Encoder Scoring  │
│ • Sliding-Window Chunker (400/50) │ │ • Sigmoid Ranking Score           │
└───────────────────┬───────────────┘ └─────────────────▲─────────────────┘
                    │ Clean Text + Metadata             │ Stage-1 Candidates
                    ▼                                   │ (Dense + Sparse)
┌─────────────────────────────────────────────────────────────────────────┐
│ LAYER 3: Embedding & Lexical Indexing Layer (src/embeddings.py)         │
│ • Lazy-loaded & RAM-cached Bi-Encoders • L2-Normalized Dense Vectors    │
│ • Query Instruction Prefixing (BGE) • Plural normalization for BM25     │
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
* **Local Web UI:** Runs via Gradio 6 on `127.0.0.1`. Initial setup or uncached model downloads may require internet access; document processing and search run locally.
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

### Layer 5: Hybrid Retrieval & Stage-2 Reranking (`src/vector_store.py` + `src/reranker.py`)
To combine semantic understanding with exact keyword recall, Stage 1 uses dense retrieval, sparse retrieval, and rank fusion, followed optionally by Stage 2 Cross-Encoder reranking:

1. **Stage 1A — Dense Semantic Search (ChromaDB + BGE Prefix):** Captures conceptual meaning and synonyms (e.g., matching *"cloud computing training"* to an AWS certificate) using cosine similarity over prefixed query vectors.
2. **Stage 1B — Sparse Lexical Search (BM25 + plural normalization):** Rewards exact keyword overlaps, rare credential IDs (`AWS-CP-9921`), and common singular/plural forms (`certificates` → `certificate`); it is not full stemming.
3. **Reciprocal Rank Fusion (RRF):** Combines the incompatible score scales of Dense Cosine Similarity (`0.0–1.0`) and unbounded BM25 scores by fusing their rank positions:
   \[\text{RRF}(d) = \frac{1}{60 + \text{rank}_{\text{dense}}(d)} + \frac{1}{60 + \text{rank}_{\text{sparse}}(d)}\]
   Documents ranking well in both lists receive a combined boost. The candidate pool grows with the requested result count and is capped by the number of indexed chunks.
4. **Stage 2 — Cross-Encoder Reranking (`src/reranker.py`):** Evaluates `(query, chunk)` pairs jointly and applies a sigmoid to its score for display. This score is a ranking aid, not a calibrated probability.

| Search Component | Best At Catching | Weak At Catching | Role in DocuSense AI |
| :--- | :--- | :--- | :--- |
| **Dense + BGE Prefix** | Synonyms, concepts, natural questions | Exact IDs, acronyms, single plural nouns | Stage 1A semantic candidate generation |
| **BM25 (Sparse)** | Exact keywords, credential IDs, common singular/plural forms | Synonyms when wording differs completely | Stage 1B lexical candidate generation |
| **RRF Fusion** | Documents ranking well in either or both lists | N/A | Score-scale-agnostic rank merger |
| **Cross-Encoder** | Deep token-level query-passage relevance | Too slow to run across an entire vault | Stage 2 candidate ranking score |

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
│   └── reranker.py         # Layer 5 (Stage 2): Cross-Encoder scoring + sigmoid score
├── tests/                  # Pytest unit tests for ingestion, retrieval, and UI
└── docs/
    ├── ARCHITECTURE.md     # System architecture overview (this document)
    ├── DESIGN.md           # Low-level component & data-flow design
    └── LEARNINGS.md        # RAG debugging & retrieval tuning notes
```
