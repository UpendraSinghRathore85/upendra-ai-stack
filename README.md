# Upendra AI Stack

A collection of independent AI projects focused on solving practical problems using machine learning, computer vision, and information retrieval.

Each project includes its own setup, architecture, and usage instructions. Refer to the individual project README for details.

## 🚀 Projects

| Project | Problem Solved | Tech Stack | Architecture Overview | Screenshots |
| --- | --- | --- | --- | --- |
| [Zero-Shot Image Classifier](./zero-shot-image-classifier/) | Add image categories without retraining by comparing query images with labeled reference images using nearest-neighbor classification. | Python, Streamlit, CLIP ViT-B/32, ChromaDB | Labeled reference image → CLIP embedding → ChromaDB → nearest-neighbor vote | [Reference-image indexing](./zero-shot-image-classifier/assets/reference-image-indexing.png) · [CIFAR-10 classification result](./zero-shot-image-classifier/assets/cifar10-classification-result.png) |
| [DocuSense AI](./docusense-ai/) | Find relevant information across PDFs, notes, saved web pages, and scanned documents using semantic and keyword search. | Python, Gradio, Sentence Transformers, ChromaDB, RapidOCR | Parse/OCR → embeddings + BM25 → RRF fusion → optional reranking | [Search with how-it-works sidebar](./docusense-ai/docs/screenshots/search-library-sidebar.png) · [File management with sidebar](./docusense-ai/docs/screenshots/add-manage-files-sidebar.png) |

## 🔐 Local-First Design

Both projects run inference and store their indexes locally.

Initial setup may require internet access to install dependencies or download model weights and datasets.

Refer to each project's README for installation instructions and additional details.