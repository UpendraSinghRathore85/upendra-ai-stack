EMBED_MODELS = {
    "BGE Small (384d - Default)": "BAAI/bge-small-en-v1.5",
    "MiniLM L6 (384d - Fast)": "sentence-transformers/all-MiniLM-L6-v2",
    "BGE Base (768d - High Accuracy)": "BAAI/bge-base-en-v1.5",
}

RERANK_MODELS = {
    "None (Vector Search Only)": None,
    "MS-MARCO MiniLM (Fast Reranker)": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "BGE Reranker Base (Deep Reranker)": "BAAI/bge-reranker-base",
}

CHROMA_DB_PATH = "./docusense_db"
VAULT_IMAGES_DIR = "./vault_images"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
