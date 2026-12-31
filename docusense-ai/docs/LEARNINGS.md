# Engineering Learnings & RAG Tuning Notes

This document captures key technical observations, debugging insights, and architectural trade-offs discovered while building **DocuSense AI**.

---

## 1. Singular vs. Plural Single-Word Query Mismatch (`certificate` vs. `certificates`)

### Observation
* Searching for **`certificate`** returned the expected AWS training certificate (hovering just above the 15% confidence cutoff).
* Searching for **`certificates`** returned **0 results**, despite targeting the exact same indexed document.

### Root Cause
1. **Short-Query Embedding Drift (`BAAI/bge-small-en-v1.5`):**
   Dense bi-encoder models are trained to map full natural-language questions to document passages rather than isolated single nouns. Changing a single word from singular to plural shifted the cosine similarity score slightly below the hard `15%` cutoff.
2. **Missing BGE Retrieval Instruction Prefix:**
   `BAAI/bge-small-en-v1.5` expects short queries to be prefixed with its standard retrieval instruction. Encoding raw single-word inputs without this prefix suppresses similarity scores.
3. **Noisy OCR Tokenization:**
   The extracted text contained fused words and broken spacing (e.g., `"CERTIFICATEOFCOMPLETION"` and `"Se rverless"`), creating distorted subword tokens that diluted semantic matching.
4. **Pure Dense Search Without Lexical Fallback:**
   Vector similarity alone does not perform stemming or lemmatization (`certificates` → `certificate`), leaving exact keyword inflections vulnerable to strict score thresholds.

### Actionable Fixes & Trade-offs
* **Prepend the BGE Query Prefix:** Format user search queries (not indexed documents) before embedding:
  ```python
  formatted_query = f"Represent this sentence for searching relevant passages: {user_query}"
  ```
* **Post-OCR Text Normalization:** Clean extracted OCR strings before chunking and indexing (e.g., splitting fused uppercase/camelCase words and fixing broken spaces) so `"CERTIFICATEOFCOMPLETION"` becomes `"CERTIFICATE OF COMPLETION"`.
* **Hybrid Search (Dense + Lexical):** Combine ChromaDB dense vector similarity with a lightweight lexical scorer (such as `BM25` or token/lemma matching) so plural and exact keyword variations reliably surface.
* **Adjust Confidence Thresholding:** Lower the minimum similarity cutoff from `15%` to `5%–10%` (or display the top-K matches with confidence indicators instead of hiding borderline results).

---

## 2. General Best Practices for Local Semantic Search
* **Descriptive Queries Perform Best:** Multi-word natural phrases (e.g., *"show my AWS cloud certificate"*) generate significantly stronger vector alignment than 1-word keyword searches.
* **Deduplication on Re-Indexing:** Hash file contents (e.g., SHA-256) prior to ingestion to prevent duplicate chunks when re-scanning local folders.
