from collections import Counter
from PIL import Image
from src.embedder import ImageEmbedder
from src.vector_store import ImageVectorStore


class VectorImageClassifier:
    """Classifies images using k-NN majority voting over vector embeddings."""

    def __init__(
        self,
        embedder: ImageEmbedder,
        vector_store: ImageVectorStore,
        top_k: int = 5,
    ):
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        self.embedder = embedder
        self.vector_store = vector_store
        self.top_k = top_k

    def predict(self, image: Image.Image) -> dict:
        """Predicts the image label and confidence based on nearest neighbors."""
        if self.vector_store.count() == 0:
            raise ValueError("Vector store is empty. Run ingestion before predicting.")

        embedding = self.embedder.embed_image(image)
        neighbors = self.vector_store.query_similar(embedding, top_k=self.top_k)

        labels = [item["label"] for item in neighbors]
        vote_counts = Counter(labels)
        predicted_label, top_votes = vote_counts.most_common(1)[0]
        confidence = top_votes / len(neighbors)

        return {
            "predicted_label": predicted_label,
            "confidence": round(confidence, 2),
            "neighbors": neighbors,
        }
