import uuid
import pytest
from PIL import Image
from src.classifier import VectorImageClassifier
from src.vector_store import ImageVectorStore


class StubEmbedder:
    """Fast stub embedder returning a fixed vector to isolate classifier logic."""

    def embed_image(self, image: Image.Image) -> list[float]:
        return [1.0, 0.0, 0.0]


@pytest.fixture
def store() -> ImageVectorStore:
    return ImageVectorStore(collection_name=f"cls_{uuid.uuid4().hex}", persist_dir=None)


def test_classifier_majority_vote(store: ImageVectorStore):
    """Verifies the classifier selects the majority neighbor label and computes confidence."""
    store.add_images(
        ids=["1", "2", "3"],
        embeddings=[
            [1.0, 0.0, 0.0],
            [0.95, 0.05, 0.0],
            [0.0, 1.0, 0.0],
        ],
        labels=["airplane", "airplane", "ship"],
    )

    classifier = VectorImageClassifier(embedder=StubEmbedder(), vector_store=store, top_k=3)
    result = classifier.predict(Image.new("RGB", (32, 32)))

    assert result["predicted_label"] == "airplane"
    assert result["confidence"] == 0.67
    assert len(result["neighbors"]) == 3


def test_classifier_raises_when_store_empty(store: ImageVectorStore):
    """Ensures predicting against an empty database raises a clear ValueError."""
    classifier = VectorImageClassifier(embedder=StubEmbedder(), vector_store=store)

    with pytest.raises(ValueError, match="Vector store is empty"):
        classifier.predict(Image.new("RGB", (32, 32)))


def test_classifier_invalid_top_k_raises(store: ImageVectorStore):
    """Ensures top_k < 1 is rejected during initialization."""
    with pytest.raises(ValueError, match="top_k must be at least 1"):
        VectorImageClassifier(embedder=StubEmbedder(), vector_store=store, top_k=0)
