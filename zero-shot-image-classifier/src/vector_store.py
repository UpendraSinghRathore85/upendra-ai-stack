import chromadb


class ImageVectorStore:
    """Manages storing and querying image embeddings in ChromaDB."""

    def __init__(
        self,
        collection_name: str = "image_classes",
        persist_dir: str | None = "./chroma_db",
    ):
        if persist_dir:
            self.client = chromadb.PersistentClient(path=persist_dir)
        else:
            self.client = chromadb.EphemeralClient()

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_images(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        labels: list[str],
    ) -> None:
        """Inserts or updates image embeddings and their ground-truth labels."""
        if not (len(ids) == len(embeddings) == len(labels)):
            raise ValueError("ids, embeddings, and labels must have the same length.")
        if not ids:
            return

        metadatas = [{"label": label} for label in labels]
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def query_similar(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        label_filter: str | None = None,
    ) -> list[dict]:
        """Finds the top_k closest stored images and returns their IDs, labels, and distances."""
        total = self.count()
        if total == 0:
            return []

        n_results = min(top_k, total)
        where_clause = {"label": label_filter} if label_filter else None

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_clause,
        )

        matches = []
        if results["ids"] and results["ids"][0]:
            for idx, item_id in enumerate(results["ids"][0]):
                matches.append(
                    {
                        "id": item_id,
                        "label": results["metadatas"][0][idx]["label"],
                        "distance": round(results["distances"][0][idx], 4),
                    }
                )
        return matches

    def count(self) -> int:
        """Returns the total number of stored vectors in the collection."""
        return self.collection.count()

    def clear(self) -> None:
        """Deletes and recreates the collection to wipe all stored vectors."""
        name = self.collection.name
        self.client.delete_collection(name=name)
        self.collection = self.client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )
