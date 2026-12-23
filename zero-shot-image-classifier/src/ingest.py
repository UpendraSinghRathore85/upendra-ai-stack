from datasets import load_dataset
from src.embedder import ImageEmbedder
from src.vector_store import ImageVectorStore


def ingest_cifar10(
    sample_size: int = 200,
    persist_dir: str | None = "./chroma_db",
    embedder: ImageEmbedder | None = None,
    store: ImageVectorStore | None = None,
) -> int:
    """Loads CIFAR-10 images, creates embeddings, and stores them in ChromaDB."""
    if sample_size < 1:
        raise ValueError("sample_size must be at least 1.")

    print(f"Loading {sample_size} samples from CIFAR-10...")
    dataset = load_dataset("uoft-cs/cifar10", split=f"train[:{sample_size}]")
    label_names = dataset.features["label"].names

    active_embedder = embedder or ImageEmbedder()
    active_store = store or ImageVectorStore(persist_dir=persist_dir)

    ids, embeddings, labels = [], [], []

    for idx, row in enumerate(dataset):
        img = row["img"]
        label_str = label_names[row["label"]]

        ids.append(f"cifar10_{idx}")
        embeddings.append(active_embedder.embed_image(img))
        labels.append(label_str)

    active_store.add_images(ids=ids, embeddings=embeddings, labels=labels)
    print(f"Successfully stored {active_store.count()} image vectors.")
    return active_store.count()


if __name__ == "__main__":
    ingest_cifar10(sample_size=200)
