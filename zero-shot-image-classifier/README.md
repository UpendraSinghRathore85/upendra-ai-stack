# 🧠 Vector-Based Image Classifier & Similarity Search

![Python](https://shields.io)
![CLIP](https://shields.io)
![ChromaDB](https://shields.io)
![Streamlit](https://shields.io)
![Tests](https://shields.io)

**Classify images and teach your model brand-new categories in seconds—zero training required.**

A 100% local-first computer vision engine powered by **CLIP (`ViT-B-32`)**, **ChromaDB**, and **Streamlit**. Drop in an image to find its closest visual matches, or label a single new example in the UI to expand the classifier's vocabulary on the fly.

---

## ⚡ Why Vector Search Beats Traditional CNNs

Traditional image classifiers lock you into fixed labels—adding even one new category means collecting hundreds of examples and retraining from scratch. This engine replaces rigid model weights with **512-dimensional semantic embeddings** and **k-Nearest Neighbors (k-NN)** search:

* **🚀 Zero-Training Extensibility:** Teach the app a new class directly through the UI with a single labeled image and classify it immediately.
* **🔒 100% Local & Private:** CLIP weights cache locally and all vectors live on disk in ChromaDB—no cloud APIs, rate limits, or data leaks.
* **🛠️ Production-Minded Engineering:** Built with clean dependency injection and backed by **15 isolated `pytest` unit tests** using `unittest.mock` and in-memory ChromaDB collections.

---

## 🏗️ How It Works

```text
[Offline Ingestion]
  CIFAR-10 Dataset ──▶ CLIP Embedder (512-d) ──▶ ChromaDB (./chroma_db)

[Online Inference]
  User Upload (UI) ──▶ CLIP Embedder (512-d) ──▶ Cosine Top-K Search ──▶ Majority Vote
```

1. **Embed:** Images are projected into a 512-dimensional semantic vector space using `clip-ViT-B-32`.
2. **Search:** ChromaDB runs an HNSW cosine similarity query to retrieve the top-K closest visual neighbors.
3. **Predict:** A weighted majority vote across the retrieved neighbors outputs the predicted class alongside confidence scores and visual matches.

---

## 🧰 Tech Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Embeddings** | `sentence-transformers` (`clip-ViT-B-32`) | Generates 512-d image vectors |
| **Vector Store** | `chromadb` (Persistent SQLite + HNSW) | Stores & queries embeddings via cosine distance |
| **Dataset** | Hugging Face `datasets` (`uoft-cs/cifar10`) | Seeds initial benchmark categories |
| **Frontend** | `streamlit` | Interactive upload, similarity explorer & live labeling UI |
| **Testing** | `pytest` & `unittest.mock` | Fast, deterministic unit test suite |

---

## 📂 Project Structure

```text
├── app.py                  # Streamlit web interface
├── src/
│   ├── embedder.py         # CLIP ViT-B-32 wrapper
│   ├── vector_store.py     # ChromaDB client & k-NN search logic
│   ├── pipeline.py         # End-to-end ingestion & classification pipeline
│   └── ingest.py           # CLI script to seed CIFAR-10 vectors
├── tests/                  # 15 isolated unit tests (mocks + in-memory DB)
└── requirements.txt        # Project dependencies
```

---

## 🚀 Quick Start

### 1. Set up your virtual environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Run the unit test suite
Executes in seconds using mocks and an in-memory vector store—no model downloads needed:
```powershell
pytest -v
```

### 3. Seed ChromaDB with CIFAR-10 vectors
```powershell
python -m src.ingest
```

### 4. Launch the Streamlit app
```powershell
streamlit run app.py
```
