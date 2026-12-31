# Zero-Shot Image Classifier

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![CLIP](https://img.shields.io/badge/Model-CLIP%20ViT--B--32-purple)
![ChromaDB](https://img.shields.io/badge/Vector%20Store-ChromaDB-orange)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![License](https://img.shields.io/badge/License-MIT-green)

## Introduction

The **Zero-Shot Image Classifier** is a local-first computer vision application for adding image categories without retraining a neural network. It embeds labeled reference images and classifies a query image by finding its nearest references and voting on their labels.

It converts images into visual embeddings with CLIP, stores those embeddings and labels in ChromaDB, and compares each query image with the nearest stored examples. Users can index reference images and labels directly from the web interface; subsequent queries can be classified against those categories.

The application includes both a Streamlit UI and a Python API that can be used for ingestion, embedding, vector search, and classification.

> **What “zero-shot” means here:** This application does not classify from text prompts such as `"a photo of a cat"`. Unlike CLIP's text-based zero-shot classification, it compares the query image to **labeled reference images** and predicts by nearest-neighbor majority vote. Here, “zero-shot” means new categories can be added without retraining the classifier; representative reference images are still required.

---

## Problem It Solves

Traditional supervised image classifiers require a fixed list of classes and a large, labeled dataset for each class. Adding a new class usually means collecting examples, preparing training data, retraining the model, and redeploying updated weights.

This project addresses that limitation by separating **feature extraction** from **class assignment**:

- CLIP creates a visual representation of an image.
- ChromaDB stores the representation with a human-readable label.
- Nearest-neighbor search finds the closest known examples.
- A majority vote over the nearest neighbors determines the predicted class.

This approach is useful for fast prototypes, internal image catalogs, domain-specific classification experiments, and applications where the available categories change frequently. A reference image should represent the category well; adding more varied references can improve coverage.

---

## What Makes It Unique

- **Zero retraining:** Add a class with one reference image and use it immediately.
- **Small local footprint:** No cloud classifier API is required for inference.
- **Persistent index:** Embeddings and labels are stored in `./chroma_db`.
- **Visual similarity:** CLIP embeddings make it possible to retrieve visually related reference images without using text labels as model prompts.
- **Simple extensibility:** New labels can be added through the UI or Python methods.
- **Testable architecture:** The embedder, vector store, classifier, and ingestion logic are separated and covered by unit tests.

> **Zero-shot behavior vs. fixed labels:** The underlying CLIP model is not trained on this application's newly submitted labels. Instead, new labels are represented by reference-image embeddings and classified through nearest-neighbor retrieval.

---

## Application Screenshots

**Add a labeled reference image**

![Reference-image indexing screen](./assets/reference-image-indexing.png)

**Classify a CIFAR-10 test image**

![CIFAR-10 dog test image classified with 60% neighbor-vote agreement](./assets/cifar10-classification-result.png)

This is one example run, not an accuracy benchmark. The displayed percentage is the share of the five nearest stored references that voted for the predicted label.

The interface provides:

1. **Generate & Index Embedding** - Upload and label a reference image.
2. **Classify Image** - Upload a query image and retrieve a predicted class.
3. **Vector Store Status** - View the number of embeddings in the persisted collection.

---

## Architecture

```mermaid
flowchart LR
    A[Reference or Query Image] --> B[PIL Image Conversion<br/>RGB]
    B --> C[CLIP ViT-B-32<br/>512-D Embedding]
    C --> D{Operation}

    D -->|Reference Image| E[Class Label + Image ID]
    E --> F[ChromaDB Collection<br/>Cosine HNSW]

    D -->|Query Image| G[Vector Similarity Query]
    F --> G
    G --> H[Top 5 Nearest Neighbors]
    H --> I[Label Majority Vote]
    I --> J[Predicted Label + Confidence]

    K[CIFAR-10 Ingestion] --> C
```

### Components

| Component | Responsibility |
| --- | --- |
| `app.py` | Streamlit interface for indexing and classification |
| `src/embedder.py` | Loads CLIP and creates 512-dimensional image embeddings |
| `src/vector_store.py` | Persists and queries vectors in ChromaDB |
| `src/classifier.py` | Runs k-NN retrieval and majority-vote classification |
| `src/ingest.py` | Seeds ChromaDB with a configurable CIFAR-10 sample |
| `tests/` | Unit tests for embedding, ingestion, storage, and classification |

### Workflow

#### Indexing workflow

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI
    participant Embedder as CLIP Embedder
    participant Store as ChromaDB

    User->>UI: Upload reference image and label
    UI->>Embedder: Convert image to RGB embedding
    Embedder-->>UI: 512-D float vector
    UI->>Store: Upsert ID, embedding, and label
    Store-->>UI: Index confirmation
```

#### Classification workflow

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI
    participant Embedder as CLIP Embedder
    participant Store as ChromaDB
    participant Classifier as Vector Classifier

    User->>UI: Upload query image
    UI->>Embedder: Create query embedding
    Embedder-->>Classifier: 512-D float vector
    Classifier->>Store: Query 5 nearest vectors
    Store-->>Classifier: IDs, labels, and cosine distances
    Classifier->>Classifier: Majority vote over neighbor labels
    Classifier-->>UI: Predicted label and vote confidence
```

### Prediction Method

The classifier queries the five nearest stored vectors by default. It counts the labels of those neighbors and selects the most common label:

```text
confidence = number of neighbors with predicted label / number of returned neighbors
```

For example, three matching labels among five neighbors produce a vote confidence of `60%`. This value represents agreement among the returned neighbors, not a calibrated probability.

---

## User Manual

### 1. Install prerequisites

- Python 3.10 or newer
- Internet access for the first CLIP or CIFAR-10 model/data download
- Enough disk space for the model cache and ChromaDB index

### 2. Create and activate a virtual environment

From this project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Seed the vector store

The default ingestion command downloads 200 CIFAR-10 training examples, creates embeddings, and persists them in `./chroma_db`.

```powershell
python -m src.ingest
```

To seed a different number of examples, use the Python API:

```powershell
python -c "from src.ingest import ingest_cifar10; ingest_cifar10(sample_size=500)"
```

### 4. Start the application

```powershell
streamlit run app.py
```

Open the local URL shown in the terminal, usually `http://localhost:8501`.

### 5. Add a reference image and label

1. Open **Generate & Index Embedding**.
2. Upload a PNG, JPG, or JPEG reference image.
3. Enter a class label, such as `Golden Retriever` or `Invoice`.
4. Select **Generate & Save Embedding**.
5. The image is converted to a 512-dimensional vector and stored with the label.

See the **Add a labeled reference image** screenshot above.

### 6. Classify a query image

1. Open **Classify Image**.
2. Upload a query PNG, JPG, or JPEG image.
3. Select **Run Classification**.
4. Review the predicted class and majority-vote confidence.

The sidebar displays the number of vectors currently stored in the collection.
See the **Classify a CIFAR-10 test image** screenshot above.

### Sample input

Use one image as a reference and another image to classify. For example, index a dog photo with the label `dog`, then upload a different dog photo as the query. The query is matched to the stored reference images; it is not compared with a text prompt.

To try the local CIFAR-10 test set, seed the reference collection first if it is empty:

```powershell
python -m src.ingest
```

Then open **Classify Image** and choose `D:\git_repos\CIFAR-10-images\test\dog\0000.jpg`. In this example run, the app predicted `dog` with `60%` neighbor-vote agreement. This is a single demonstration, not a held-out accuracy result; the image is used as a query and is not added to the reference index.

### Privacy and internet access

Image embedding, vector search, and classification run locally; the app does not send images to a hosted inference API. Internet access is needed to install dependencies and, unless already cached or available under `./models/clip-ViT-B-32`, download the CLIP model. The optional CIFAR-10 ingestion command also downloads its dataset. Once these assets are present locally, classification does not require internet access.

---

## Technical Guide

### Project structure

```text
zero-shot-image-classifier/
├── app.py                  # Streamlit application
├── assets/
│   ├── application-preview.png
│   ├── cifar10-classification-result.png
│   └── reference-image-indexing.png
├── chroma_db/              # Persisted local vector database
├── requirements.txt        # Runtime and test dependencies
├── src/
│   ├── classifier.py       # k-NN majority-vote classifier
│   ├── embedder.py         # CLIP embedding wrapper
│   ├── ingest.py           # CIFAR-10 ingestion entry point
│   └── vector_store.py     # ChromaDB persistence and search
└── tests/
    ├── test_classifier.py
    ├── test_embedder.py
    ├── test_ingest.py
    └── test_vector_store.py
```

### Core technologies

| Layer | Technology | Purpose |
| --- | --- | --- |
| Embedding model | `sentence-transformers`, `clip-ViT-B-32` | Converts PIL images into 512-D vectors |
| Vector database | ChromaDB | Persists vectors, metadata, and cosine HNSW search |
| Dataset | Hugging Face `datasets` | Supplies CIFAR-10 reference images |
| UI | Streamlit | Provides upload, indexing, and prediction workflows |
| Image handling | Pillow | Normalizes images to RGB |
| Testing | pytest | Covers isolated components and error cases |

### Embedding configuration

`ImageEmbedder` checks `./models/clip-ViT-B-32` first. If that directory exists, it loads the model with `local_files_only=True`. Otherwise, it loads `clip-ViT-B-32` through Sentence Transformers.

Every image is converted to RGB before encoding. The returned vector is converted from NumPy data to a Python list of 512 floats.

### Vector database configuration

`ImageVectorStore` uses:

- Collection: `image_classes`
- Persistence directory: `./chroma_db`
- Distance metric: cosine similarity
- Metadata field: `label`
- Query method: nearest-neighbor search

The `upsert` operation uses a generated UUID or CIFAR-10 image ID as the record key. Reusing an existing ID replaces that record.

### Python API example

```python
from PIL import Image

from src.embedder import ImageEmbedder
from src.vector_store import ImageVectorStore
from src.classifier import VectorImageClassifier

embedder = ImageEmbedder()
store = ImageVectorStore()
classifier = VectorImageClassifier(
    embedder=embedder,
    vector_store=store,
    top_k=5,
)

reference = Image.open("reference.jpg")
embedding = embedder.embed_image(reference)
store.add_images(
    ids=["example_1"],
    embeddings=[embedding],
    labels=["Example Category"],
)

query = Image.open("query.jpg")
prediction = classifier.predict(query)
print(prediction)
```

### Running tests

```powershell
python -m pytest -v
```

The tests isolate model and database behavior where possible, including mocked Sentence Transformers, stub embeddings, and in-memory vector stores.

### Resetting the index

Use the vector store API to clear all records:

```python
from src.vector_store import ImageVectorStore

ImageVectorStore().clear()
```

Deleting `./chroma_db` while the application is stopped will also remove the persisted collection. Re-run ingestion or add labels again to rebuild it.

---

## Limitations

- Classification accuracy depends on the quality and diversity of the reference images.
- The confidence score is a neighbor-vote proportion, not a calibrated model probability.
- The default ingestion script seeds only 200 CIFAR-10 examples.
- ChromaDB and the CLIP model cache add local disk usage.
- No held-out accuracy or latency benchmark is currently published; results depend on the reference set and machine.
- Initial dependency, model, or optional CIFAR-10 downloads require network access unless the assets are already available locally.

## License

MIT License
