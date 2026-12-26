# Project Context: DocuSense AI
**Tagline:** 100% Local. Offline Intelligence for Your Personal Files.

## 1. Python Environment & Execution Commands
- **Python Version:** Python 3.10+ (Windows PowerShell environment).
- **Shared Virtual Environment:** Always use the monorepo-level virtual environment located at `..\venv\` (`D:\git_repos\upendra-ai-stack\venv`).
  - Activate (PowerShell): `..\venv\Scripts\Activate.ps1`
  - Install dependencies: `..\venv\Scripts\python.exe -m pip install -r requirements.txt`
  - Run app: `..\venv\Scripts\python.exe app.py`
  - Run all unit tests: `..\venv\Scripts\python.exe -m pytest -v`
- Never create a duplicate `.venv` inside `docusense-ai/` and never suggest global `pip` or system Python paths; always prefix terminal commands with `..\venv\`.

## 2. Architecture & Folder Structure (5-Module Single-Responsibility Design)
- `app.py`: Gradio 6 UI entry point (`server_name="127.0.0.1"`, `share=False`, `theme=gr.themes.Soft()`, `analytics_enabled=False` inside `demo.launch()`).
- `src/config.py`: Centralized configuration for embedding models (`EMBED_MODELS`), reranker models (`RERANK_MODELS`), chunk sizes (`400` chars, `50` overlap), and local storage paths (`./docusense_db`, `./vault_images`).
- `src/ingest.py`: Multi-format document parsing and overlapping text chunking:
  - `.pdf` -> `PyMuPDF` (`fitz`) page-by-page extraction.
  - `.html` / `.htm` -> `BeautifulSoup4` (strips `<script>`, `<style>`, `<nav>`, `<footer>`).
  - `.png` / `.jpg` / `.jpeg` -> `RapidOCR` (`rapidocr-onnxruntime`) for text extraction + copies image to `./vault_images/` for UI gallery previews.
  - `.txt` / `.md` -> Direct UTF-8 text read.
- `src/embeddings.py`: Loads and caches `SentenceTransformer` models in memory (`_EMBED_CACHE`) and exposes `embed_texts(texts, model_id)` returning L2-normalized vectors.
- `src/reranker.py`: Loads and caches `CrossEncoder` models in memory (`_RERANK_CACHE`) and exposes `rerank_candidates(query, candidates, rerank_model_id)` with sigmoid confidence scoring (`0–100%`).
- `src/vector_store.py`: Manages persistent ChromaDB (`./docusense_db`) with separate collections per embedding model (`get_collection_for_model(embed_model_id)`), `add_records()`, and `search_vault()` orchestrating Stage-1 vector search + Stage-2 reranking.

## 3. Mandatory Unit Testing Standards (`tests/`)
Every module in `src/` MUST have a dedicated unit test file under `tests/` using `pytest`:
- `tests/test_config.py` -> Validates model dictionaries, chunk parameters (`CHUNK_SIZE > CHUNK_OVERLAP`), and path constants.
- `tests/test_ingest.py` -> Tests overlapping text chunking, HTML tag stripping, TXT/MD reading, PDF page extraction, and certificate OCR processing (using `tmp_path`).
- `tests/test_embeddings.py` -> Tests Bi-Encoder model caching (`_EMBED_CACHE`), empty input handling, and L2-normalized vector output shapes.
- `tests/test_reranker.py` -> Tests Cross-Encoder model caching (`_RERANK_CACHE`), `None` reranker bypass, sigmoid score calculation, and candidate re-ordering.
- `tests/test_vector_store.py` -> Tests per-model collection isolation, upserts, empty collection handling, `file_type` metadata filtering, and end-to-end `search_vault()` orchestration.

## 4. Coding & Privacy Rules
1. **Strict Offline Guarantee:** Never suggest cloud APIs (OpenAI, Pinecone, etc.). All models run locally.
2. **Single Responsibility:** Keep UI in `app.py`, parsing in `ingest.py`, encoding in `embeddings.py`, reranking in `reranker.py`, and ChromaDB logic in `vector_store.py`.
3. **Collection Isolation:** Never mix embeddings from different models in one ChromaDB collection.
4. **Privacy:** Never commit `venv/`, `docusense_db/`, `vault_images/`, or `data/*` contents.
