from src.config import (
    EMBED_MODELS,
    RERANK_MODELS,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    CHROMA_DB_PATH,
    VAULT_IMAGES_DIR,
)

def test_model_dictionaries_not_empty():
    assert len(EMBED_MODELS) >= 1
    assert len(RERANK_MODELS) >= 1
    assert "BAAI/bge-small-en-v1.5" in EMBED_MODELS.values()

def test_chunk_parameters_valid():
    assert isinstance(CHUNK_SIZE, int) and CHUNK_SIZE > 0
    assert isinstance(CHUNK_OVERLAP, int) and CHUNK_OVERLAP >= 0
    assert CHUNK_SIZE > CHUNK_OVERLAP

def test_storage_paths_defined():
    assert CHROMA_DB_PATH
    assert VAULT_IMAGES_DIR
