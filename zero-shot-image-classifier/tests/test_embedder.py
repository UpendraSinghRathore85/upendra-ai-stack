from unittest.mock import MagicMock, patch
import numpy as np
import pytest
from PIL import Image
from src.embedder import ImageEmbedder


@pytest.fixture
def mock_sentence_transformer():
    """Patches SentenceTransformer so no model weights are downloaded or loaded."""
    with patch("src.embedder.SentenceTransformer") as mock_cls:
        mock_instance = MagicMock()
        mock_instance.encode.return_value = np.ones(512, dtype=np.float32)
        mock_cls.return_value = mock_instance
        yield mock_cls, mock_instance


def test_init_loads_local_model_when_present(mock_sentence_transformer):
    """Verifies ImageEmbedder loads with local_files_only=True when local weights exist."""
    mock_cls, _ = mock_sentence_transformer

    with patch("src.embedder.os.path.exists", return_value=True):
        ImageEmbedder(model_path="./models/clip-ViT-B-32")

    mock_cls.assert_called_once_with("./models/clip-ViT-B-32", local_files_only=True)



def test_init_falls_back_to_hub_when_local_missing(mock_sentence_transformer):
    """Verifies ImageEmbedder falls back to Hugging Face ID when local folder is missing."""
    mock_cls, _ = mock_sentence_transformer

    with patch("src.embedder.os.path.exists", return_value=False):
        ImageEmbedder(model_path="./models/missing-model")

    mock_cls.assert_called_once_with("clip-ViT-B-32")


def test_embed_image_returns_512_python_floats(mock_sentence_transformer):
    """Ensures numpy arrays returned by the model are converted to standard Python floats."""
    _, mock_instance = mock_sentence_transformer
    embedder = ImageEmbedder()
    dummy_img = Image.new("RGB", (64, 64), color="blue")

    vector = embedder.embed_image(dummy_img)

    mock_instance.encode.assert_called_once()
    assert isinstance(vector, list)
    assert len(vector) == 512
    assert all(isinstance(val, float) for val in vector)


def test_embed_image_converts_non_rgb_to_rgb(mock_sentence_transformer):
    """Verifies grayscale (L) and transparent (RGBA) images are converted to RGB before encoding."""
    _, mock_instance = mock_sentence_transformer
    embedder = ImageEmbedder()

    for mode in ("L", "RGBA"):
        img = Image.new(mode, (32, 32))
        embedder.embed_image(img)

        passed_img = mock_instance.encode.call_args[0][0]
        assert isinstance(passed_img, Image.Image)
        assert passed_img.mode == "RGB"
