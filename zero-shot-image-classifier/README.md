Vector-Based Image Classifier & Similarity Search

A 100% local-first image classification engine built with CLIP (ViT-B-32), ChromaDB, and Streamlit—designed to classify images and learn new categories on the fly without retraining a neural network.

Why This Approach?

Traditional CNN classifiers require large labeled datasets and full retraining whenever a new category is added. This project replaces rigid retraining with embedding-based k-Nearest Neighbors (k-NN) similarity search:
• Zero-Training Extensibility: Add new labeled images directly in the UI and classify that category immediately.
• 100% Local & Private: CLIP weights are cached locally and all 512-d vectors live on disk in ChromaDB—no external APIs or cloud uploads.
• Production-Minded Engineering: Modular architecture with dependency injection and 15 fast, isolated pytest unit tests using unittest.mock and in-memory ChromaDB collections.

Architecture
[Offline Ingestion]  CIFAR-10 Dataset ──▶ CLIP Embedder (512-d) ──▶ ChromaDB (./chroma_db)
                                                                             │
[Online Inference]   User Upload (UI) ──▶ CLIP Embedder (512-d) ──▶ Cosine Top-K Search ──▶ Majority Vote


Tech Stack

• Embeddings: sentence-transformers (clip-ViT-B-32)
• Vector Database: chromadb (Persistent SQLite + HNSW Cosine Index)
• Dataset: Hugging Face datasets (uoft-cs/cifar10)
• Frontend: streamlit
• Testing: pytest & unittest.mock

Project Structure


Quick Start

powershell
# 1. Setup environment
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 2. Run unit test suite (runs in seconds using mocks & in-memory DB)
pytest -v

# 3. Populate local ChromaDB with CIFAR-10 sample vectors
python -m src.ingest

# 4. Launch Streamlit app
streamlit run app.py
