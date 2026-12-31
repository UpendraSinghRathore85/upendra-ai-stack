"""Persistent ChromaDB storage and two-stage hybrid retrieval orchestration."""

import re
import time
import chromadb
from chromadb.api.models.Collection import Collection
from rank_bm25 import BM25Okapi
from src.config import CHROMA_DB_PATH
from src.embeddings import embed_texts, tokenize_for_bm25
from src.reranker import rerank_candidates

chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
_BM25_CACHE: dict[str, dict] = {}


def _sanitize_collection_name(embed_model_id: str) -> str:
    """Generates a valid, model-specific ChromaDB collection name."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", embed_model_id)
    return f"vault_{cleaned}"[:50]


def get_collection_for_model(embed_model_id: str) -> Collection:
    """Fetches or creates an isolated ChromaDB collection per embedding model."""
    name = _sanitize_collection_name(embed_model_id)
    return chroma_client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


def _rebuild_bm25_index(collection: Collection) -> dict:
    """Rebuilds and caches the in-memory BM25Okapi index from ChromaDB chunks."""
    data = collection.get(include=["documents", "metadatas"])
    ids = data.get("ids") or []
    docs = data.get("documents") or []
    metas = data.get("metadatas") or []

    tokenized_corpus = [tokenize_for_bm25(doc) for doc in docs]
    bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    state = {"ids": ids, "documents": docs, "metadatas": metas, "bm25": bm25}
    _BM25_CACHE[collection.name] = state
    return state


def _get_bm25_state(collection: Collection) -> dict:
    """Returns the cached BM25 index for a collection, building it on first access."""
    if collection.name not in _BM25_CACHE:
        return _rebuild_bm25_index(collection)
    return _BM25_CACHE[collection.name]


def add_records(records: list[dict], embed_model_id: str) -> tuple[int, float]:
    """Encodes chunked records, upserts into ChromaDB, and refreshes BM25."""
    if not records:
        return 0, 0.0

    start_t = time.perf_counter()
    collection = get_collection_for_model(embed_model_id)

    ids = [r["id"] for r in records]
    texts = [r["text"] for r in records]
    metadatas = [r["metadata"] for r in records]
    ids_by_source: dict[str, set[str]] = {}
    for record in records:
        source = record["metadata"]["source"]
        ids_by_source.setdefault(source, set()).add(record["id"])

    embeddings = embed_texts(texts, embed_model_id, is_query=False)

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    for source, current_ids in ids_by_source.items():
        existing_ids = collection.get(where={"source": source}, include=[])["ids"]
        stale_ids = [record_id for record_id in existing_ids if record_id not in current_ids]
        if stale_ids:
            collection.delete(ids=stale_ids)

    # Keep lexical BM25 index synchronized with ChromaDB
    _rebuild_bm25_index(collection)

    elapsed_ms = round((time.perf_counter() - start_t) * 1000.0, 1)
    return len(records), elapsed_ms


def _sparse_bm25_search(
    collection: Collection,
    query: str,
    pool_size: int,
    file_filter: str,
) -> list[dict]:
    """Executes Stage-1B sparse lexical keyword search with plural normalization."""
    state = _get_bm25_state(collection)
    bm25: BM25Okapi | None = state["bm25"]
    if bm25 is None or not state["ids"]:
        return []

    query_tokens = tokenize_for_bm25(query)
    if not query_tokens:
        return []

    scores = bm25.get_scores(query_tokens)
    hits = []
    for idx, score in enumerate(scores):
        if score <= 0:
            continue
        meta = state["metadatas"][idx]
        if file_filter != "All" and meta.get("file_type") != file_filter:
            continue
        hits.append((score, idx))

    hits.sort(key=lambda x: x[0], reverse=True)
    return [
        {
            "id": state["ids"][idx],
            "text": state["documents"][idx],
            "metadata": state["metadatas"][idx],
            "dense_score": 0.0,
        }
        for _, idx in hits[:pool_size]
    ]


def _fuse_hybrid_candidates(
    raw_dense: dict,
    sparse_hits: list[dict],
    pool_size: int,
    rrf_k: int = 60,
) -> list[dict]:
    """Merges Dense and Sparse rankings using Reciprocal Rank Fusion (RRF)."""
    dense_ids = raw_dense.get("ids", [[]])[0]
    dense_docs = raw_dense.get("documents", [[]])[0]
    dense_metas = raw_dense.get("metadatas", [[]])[0]
    dense_dists = raw_dense.get("distances", [[]])[0]

    rrf_scores: dict[str, float] = {}
    candidate_map: dict[str, dict] = {}

    for rank, (doc_id, doc, meta, dist) in enumerate(
        zip(dense_ids, dense_docs, dense_metas, dense_dists), start=1
    ):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
        candidate_map[doc_id] = {
            "text": doc,
            "metadata": meta,
            "dense_score": round((1.0 - dist) * 100.0, 1),
        }

    for rank, item in enumerate(sparse_hits, start=1):
        doc_id = item["id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
        if doc_id not in candidate_map:
            candidate_map[doc_id] = {
                "text": item["text"],
                "metadata": item["metadata"],
                "dense_score": 0.0,
            }

    sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

    return [
        {
            "text": candidate_map[doc_id]["text"],
            "metadata": candidate_map[doc_id]["metadata"],
            "initial_rank": rank,
            "final_score": candidate_map[doc_id]["dense_score"]
            if candidate_map[doc_id]["dense_score"] > 0
            else round(min(100.0, (rrf_scores[doc_id] / 0.033) * 100.0), 1),
        }
        for rank, doc_id in enumerate(sorted_ids[:pool_size], start=1)
    ]


def search_vault(
    query: str,
    embed_model_id: str,
    rerank_model_id: str | None = None,
    file_filter: str = "All",
    top_k: int = 3,
) -> dict:
    """Executes Stage-1 Hybrid search (Dense + BM25 + RRF) followed by Stage-2 reranking."""
    start_t = time.perf_counter()
    collection = get_collection_for_model(embed_model_id)

    if not query.strip() or collection.count() == 0:
        return {"results": [], "latency_ms": 0.0}

    query_embedding = embed_texts([query], embed_model_id, is_query=True)
    where_clause = None if file_filter == "All" else {"file_type": file_filter}
    candidate_pool_size = min(max(top_k * 3, 10), collection.count())

    # Stage 1A: Dense Vector Search
    raw_dense = collection.query(
        query_embeddings=query_embedding,
        n_results=candidate_pool_size,
        where=where_clause,
        include=["documents", "metadatas", "distances"],
    )

    # Stage 1B: Sparse BM25 Lexical Search
    sparse_hits = _sparse_bm25_search(
        collection=collection,
        query=query,
        pool_size=candidate_pool_size,
        file_filter=file_filter,
    )

    # Merge via Reciprocal Rank Fusion
    candidates = _fuse_hybrid_candidates(raw_dense, sparse_hits, candidate_pool_size)
    if not candidates:
        return {"results": [], "latency_ms": 0.0}

    # Stage 2: Cross-Encoder Reranking
    ranked = rerank_candidates(query, candidates, rerank_model_id)
    elapsed_ms = round((time.perf_counter() - start_t) * 1000.0, 1)
    return {"results": ranked[:top_k], "latency_ms": elapsed_ms}


def get_collection_stats(embed_model_id: str) -> str:
    """Returns a formatted summary of indexed chunks for the selected model."""
    collection = get_collection_for_model(embed_model_id)
    return f"📦 Collection `{collection.name}`: **{collection.count()}** indexed chunks"
