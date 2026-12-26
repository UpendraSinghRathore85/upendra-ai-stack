---
applyTo: "tests/**/*.py"
---
# Unit Testing Standards for DocuSense AI

## 1. Test Execution Environment
- Always run tests using the monorepo-level virtual environment at `..\venv\`:
  `..\venv\Scripts\python.exe -m pytest -v`
- Never suggest global `pytest`, system Python, or a duplicate local `.venv` command.

## 2. Strict Disk & Database Isolation
- Tests MUST NEVER write to production local folders (`./docusense_db`, `./vault_images`, or `./data`).
- Always use pytest's built-in `tmp_path` and `monkeypatch` fixtures:
  - **ChromaDB Isolation:** Override `src.vector_store.chroma_client` with `chromadb.PersistentClient(path=str(tmp_path / "test_chroma_db"))`.
  - **Image Storage Isolation:** Override `src.ingest.VAULT_IMAGES_DIR` with `str(tmp_path / "vault_images")`.
  - **Sample Files:** Generate temporary `.pdf`, `.html`, `.md`, and `.png` test files inside `tmp_path` dynamically during the test run.

## 3. Per-Module Coverage Requirements (5 Modules = 5 Test Files)
Every module in `src/` must maintain a dedicated test file in `tests/`:
- `tests/test_config.py` -> Validate `EMBED_MODELS`, `RERANK_MODELS`, `CHUNK_SIZE > CHUNK_OVERLAP`, and storage path constants.
- `tests/test_ingest.py` -> Test sliding-window chunk overlap, whitespace normalization, HTML tag stripping (`<script>`, `<style>`, `<nav>`, `<footer>`), PDF page metadata, Markdown/TXT reading, and certificate image OCR extraction.
- `tests/test_embeddings.py` -> Test `get_embedder()` caching, `embed_texts([])` empty input edge case, vector dimensions, and unit norm (`~1.0`).
- `tests/test_reranker.py` -> Test `get_reranker(None)` returning `None`, caching in `_RERANK_CACHE`, sigmoid confidence scaling (`0–100`), and descending rank sorting.
- `tests/test_vector_store.py` -> Test per-model ChromaDB collection isolation, empty collection behavior, document upserts, `file_type` metadata filtering, and `search_vault()` integration.

## 4. Test Design Rules
- Include both **happy-path tests** and **edge-case tests** (empty strings, empty lists, empty vector collections, non-matching filters).
- Keep test names descriptive (`test_<function>_<expected_behavior>`).
- Ensure tests run 100% offline without making network requests.
