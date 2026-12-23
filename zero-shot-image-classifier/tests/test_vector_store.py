import uuid
import pytest
from src.vector_store import ImageVectorStore


@pytest.fixture
def store() -> ImageVectorStore:
    """Creates a fresh, isolated in-memory vector store for each test."""
    unique_collection = f"test_col_{uuid.uuid4().hex}"
    return ImageVectorStore(collection_name=unique_collection, persist_dir=None)


def test_add_and_count_images(store: ImageVectorStore):
    """Verifies adding vectors updates the total count properly."""
    assert store.count() == 0

    store.add_images(
        ids=["img1", "img2"],
        embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        labels=["cat", "dog"],
    )

    assert store.count() == 2


def test_upsert_overwrites_existing_id(store: ImageVectorStore):
    """Verifies re-adding the same ID updates the record rather than duplicating it."""
    store.add_images(
        ids=["img1"],
        embeddings=[[1.0, 0.0, 0.0]],
        labels=["cat"],
    )
    store.add_images(
        ids=["img1"],
        embeddings=[[0.0, 1.0, 0.0]],
        labels=["dog"],
    )

    assert store.count() == 1
    results = store.query_similar(query_embedding=[0.0, 1.0, 0.0], top_k=1)
    assert results[0]["label"] == "dog"


def test_add_mismatched_lengths_raises_value_error(store: ImageVectorStore):
    """Ensures mismatched input lists raise a clear ValueError."""
    with pytest.raises(ValueError, match="same length"):
        store.add_images(
            ids=["img1", "img2"],
            embeddings=[[1.0, 0.0, 0.0]],
            labels=["cat", "dog"],
        )


def test_query_similar_returns_closest_matches(store: ImageVectorStore):
    """Verifies cosine similarity ordering from closest to farthest."""
    store.add_images(
        ids=["cat_1", "cat_2", "dog_1"],
        embeddings=[
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 0.0, 1.0],
        ],
        labels=["cat", "cat", "dog"],
    )

    matches = store.query_similar(query_embedding=[0.95, 0.05, 0.0], top_k=2)

    assert len(matches) == 2
    assert matches[0]["id"] == "cat_1"
    assert matches[0]["label"] == "cat"
    assert matches[1]["id"] == "cat_2"
    assert matches[0]["distance"] <= matches[1]["distance"]


def test_query_with_label_filter(store: ImageVectorStore):
    """Verifies metadata filtering restricts search results to a specific label."""
    store.add_images(
        ids=["cat_1", "dog_1"],
        embeddings=[
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        labels=["cat", "dog"],
    )

    matches = store.query_similar(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=5,
        label_filter="dog",
    )

    assert len(matches) == 1
    assert matches[0]["id"] == "dog_1"
    assert matches[0]["label"] == "dog"


def test_query_empty_store_returns_empty_list(store: ImageVectorStore):
    """Ensures querying an empty collection safely returns an empty list."""
    assert store.query_similar(query_embedding=[1.0, 0.0, 0.0], top_k=5) == []


def test_clear_removes_all_vectors(store: ImageVectorStore):
    """Verifies clear() wipes all stored vectors and resets count to 0."""
    store.add_images(
        ids=["img1", "img2"],
        embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        labels=["cat", "dog"],
    )
    assert store.count() == 2

    store.clear()

    assert store.count() == 0
