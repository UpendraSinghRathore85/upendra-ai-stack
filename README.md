# Upendra AI Stack

A collection of independent AI projects focused on solving practical problems using machine learning, computer vision, and information retrieval.

Each project includes its own setup, architecture, and usage instructions. Refer to the individual project README for details.

## 🚀 Projects

| S.No | Project Name | Problem Solved | Tech Stack | Architecture Overview | Engineering Highlights | Screenshots |
| ---: | --- | --- | --- | --- | --- | --- |
| 1 | [Zero-Shot Image Classifier](./zero-shot-image-classifier/) | Add image categories without retraining by comparing query images with labeled reference images using nearest-neighbor classification. | Python, Streamlit, CLIP ViT-B/32, ChromaDB | CLIP → ChromaDB → k-NN → Classification | CLIP image embeddings, cosine similarity search, reference-image k-NN classification, incremental category onboarding, and automated testing. | CIFAR-10 classification screenshot |
| 2 | [DocuSense AI](./docusense-ai/) | Find relevant information across PDFs, notes, saved web pages, and scanned documents using 6, Sentence Transformers, ChromaDB, RapidOCR | OCR/Parsing → Embeddings → Hybrid Search → Reranking | Multi-format ingestion, offline OCR, semantic search, BM25 + RRF hybrid retrieval, Cross-Encoder reranking, and automated testing. | Search-library screenshot · File-management screenshot |

## 🔐 Local-First Design

Both projects run inference and store their indexes locally.

Initial setup may require internet access to install dependencies or download model weights and datasets.

Refer to each project's README for installation instructions and additional details.