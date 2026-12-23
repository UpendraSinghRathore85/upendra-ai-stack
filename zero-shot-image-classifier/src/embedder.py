import os

from PIL import Image
from sentence_transformers import SentenceTransformer


class ImageEmbedder:
    """Generates vector embeddings from PIL images using a CLIP model."""

    def __init__(self, model_path: str = "./models/clip-ViT-B-32"):
        if os.path.exists(model_path):
            self.model = SentenceTransformer(model_path, local_files_only=True)
        else :
            self.model = SentenceTransformer("clip-ViT-B-32")


    def embed_image(self, image: Image.Image) -> list[float]:
        """Converts a single RGB PIL Image into a list of floats."""
        rgb_image = image.convert("RGB")
        embedding = self.model.encode(rgb_image)
        return embedding.tolist()
