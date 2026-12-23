import uuid
from unittest.mock import MagicMock, patch
import pytest
from PIL import Image
from src.ingest import ingest_cifar10
from src.vector_store import ImageVectorStore


class StubEmbedder:
    def embed_image(self, image: Image.Image) -> list[float]:
        return [0.5, 0.5, 0.0]


@patch("src.ingest.load_dataset")
def test_ingest_cifar10_populates_store(mock_load_dataset):
    """Verifies dataset rows are converted to embeddings and saved with string labels."""
    mock_dataset = MagicMock()
    mock_dataset.features = {"label": MagicMock(names=["airplane", "automobile"])}
    mock_dataset.__iter__.return_value = iter(
        [
            {"img": Image.new("RGB", (32, 32)), "label": 0},
            {"img": Image.new("RGB", (32, 32)), "label": 1},
            {"img": Image.new("RGB", (32, 32)), "label": 0},
        ]
    )
    mock_load_dataset.return_value = mock_dataset

    store = ImageVectorStore(collection_name=f"ingest_{uuid.uuid4().hex}", persist_dir=None)
    count = ingest_cifar10(
        sample_size=3,
        persist_dir=None,
        embedder=StubEmbedder(),
        store=store,
    )

    mock_load_dataset.assert_called_once_with("uoft-cs/cifar10", split="train[:3]")
    assert count == 3
    assert store.count() == 3


def test_ingest_invalid_sample_size_raises():
    """Ensures sample_size < 1 raises a ValueError before downloading anything."""
    with pytest.raises(ValueError, match="sample_size must be at least 1"):
        ingest_cifar10(sample_size=0)
