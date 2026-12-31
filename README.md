# Upendra AI Stack

This repository contains independent AI projects. Each project has its own setup and usage instructions; see its README for details.

| S.No | Project Name | Problem Solved | Tech Stack | Engineering Highlights | Screenshots |
| ---: | --- | --- | --- | --- | --- |
| 1 | [Zero-Shot Image Classifier](./zero-shot-image-classifier/README.md) | Add image categories without retraining: compares a query image with labeled reference images and votes among the nearest matches. This is reference-image classification, not CLIP's text-prompt zero-shot method. | Python, Streamlit, CLIP ViT-B/32, ChromaDB | Reference-image k-NN classification, incremental category onboarding, modular API, and component testing. | [CIFAR-10 classification screenshot](./zero-shot-image-classifier/assets/cifar10-classification-result.png) |
| 2 | [DocuSense AI](./docusense-ai/README.md) | Find relevant passages across PDFs, notes, saved web pages, and scans instead of manually searching files one by one. | Python, Gradio, Sentence Transformers, ChromaDB, RapidOCR | Multi-format ingestion, local-first ML workflows, hybrid information retrieval, and testable components. | [Search-library screenshot](./docusense-ai/docs/screenshots/search-library.png) · [File-management screenshot](./docusense-ai/docs/screenshots/add-manage-files.png) |

Both projects run inference and store their indexes locally. Their first setup may need internet access to install dependencies or download model/data assets; see each project README for details.
