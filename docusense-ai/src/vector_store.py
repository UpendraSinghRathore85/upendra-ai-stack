"""Persistent ChromaDB storage and two-stage retrieval orchestration."""

import re
import time
import chromadb
from chromadb.api.models.Collection import Collection
from src.config import CHROMA_DB_PATH
from src.embeddings import embed_texts
from src.reranker import rerank_candidates

chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)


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


def add_records(records: list[dict], embed_model_id: str) -> tuple[int, float]:
    """Encodes chunked records and upserts them into ChromaDB.

    Args:
        records: List of dicts with keys 'id', 'text', and 'metadata'.
        embed_model_id: Target embedding model identifier.

    Returns:
        Tuple of (number_of_records_added, elapsed_time_in_ms).
    """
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

    embeddings = embed_texts(texts, embed_model_id)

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

    elapsed_ms = round((time.perf_counter() - start_t) * 1000.0, 1)
    return len(records), elapsed_ms


def _build_stage1_candidates(raw_results: dict) -> list[dict]:
    """Formats raw ChromaDB query output into standardized candidate dicts."""
    docs = raw_results.get("documents", [[]])[0]
    metas = raw_results.get("metadatas", [[]])[0]
    distances = raw_results.get("distances", [[]])[0]

    return [
        {
            "text": doc,
            "metadata": meta,
            "initial_rank": rank,
            "final_score": round((1.0 - dist) * 100.0, 1),
        }
        for rank, (doc, meta, dist) in enumerate(zip(docs, metas, distances), start=1)
    ]


def search_vault(
    query: str,
    embed_model_id: str,
    rerank_model_id: str | None = None,
    file_filter: str = "All",
    top_k: int = 3,
) -> dict:
    """Executes Stage-1 vector search followed by optional Stage-2 reranking."""
    start_t = time.perf_counter()
    collection = get_collection_for_model(embed_model_id)

    if not query.strip() or collection.count() == 0:
        return {"results": [], "latency_ms": 0.0}

    query_embedding = embed_texts([query], embed_model_id)
    where_clause = None if file_filter == "All" else {"file_type": file_filter}
    candidate_pool_size = min(max(top_k * 3, 10), collection.count())

    raw_results = collection.query(
        query_embeddings=query_embedding,
        n_results=candidate_pool_size,
        where=where_clause,
        include=["documents", "metadatas", "distances"],
    )

    candidates = _build_stage1_candidates(raw_results)
    if not candidates:
        return {"results": [], "latency_ms": 0.0}

    ranked = rerank_candidates(query, candidates, rerank_model_id)
    elapsed_ms = round((time.perf_counter() - start_t) * 1000.0, 1)
    return {"results": ranked[:top_k], "latency_ms": elapsed_ms}


def get_collection_stats(embed_model_id: str) -> str:
    """Returns a formatted summary of indexed chunks for the selected model."""
    collection = get_collection_for_model(embed_model_id)
    return f"📦 Collection `{collection.name}`: **{collection.count()}** indexed chunks"
