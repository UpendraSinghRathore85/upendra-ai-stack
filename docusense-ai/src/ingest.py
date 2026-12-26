import os
import shutil
import pymupdf
from bs4 import BeautifulSoup
from rapidocr_onnxruntime import RapidOCR
from src.config import VAULT_IMAGES_DIR, CHUNK_SIZE, CHUNK_OVERLAP

ocr_engine = RapidOCR()
os.makedirs(VAULT_IMAGES_DIR, exist_ok=True)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Normalizes whitespace and splits text into overlapping chunks."""
    text = " ".join(text.split())
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def process_file(file_path: str) -> list[dict]:
    """Parses PDF, HTML, Certificate Image (OCR), or TXT/MD into chunked records."""
    filename = os.path.basename(file_path)
    ext = os.path.splitext(filename)[1].lower()
    records = []

    if ext == ".pdf":
        doc = pymupdf.open(file_path)
        for page_num, page in enumerate(doc, start=1):
            for idx, chunk in enumerate(chunk_text(page.get_text("text"))):
                records.append({
                    "id": f"{filename}_p{page_num}_c{idx}",
                    "text": chunk,
                    "metadata": {
                        "source": filename,
                        "file_type": "PDF",
                        "location": f"Page {page_num}",
                        "image_path": "",
                    },
                })
        doc.close()

    elif ext in [".html", ".htm"]:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            soup = BeautifulSoup(f.read(), "html.parser")
            for tag in soup(["script", "style", "nav", "footer"]):
                tag.decompose()
            clean_text = soup.get_text(separator=" ")

        for idx, chunk in enumerate(chunk_text(clean_text)):
            records.append({
                "id": f"{filename}_c{idx}",
                "text": chunk,
                "metadata": {
                    "source": filename,
                    "file_type": "HTML",
                    "location": "Web Page",
                    "image_path": "",
                },
            })

    elif ext in [".png", ".jpg", ".jpeg"]:
        saved_img_path = os.path.join(VAULT_IMAGES_DIR, filename)
        shutil.copy2(file_path, saved_img_path)

        ocr_result, _ = ocr_engine(file_path)
        full_text = " ".join([line[1] for line in ocr_result]) if ocr_result else ""

        for idx, chunk in enumerate(chunk_text(full_text)):
            records.append({
                "id": f"{filename}_c{idx}",
                "text": chunk,
                "metadata": {
                    "source": filename,
                    "file_type": "Certificate Image",
                    "location": "OCR Scan",
                    "image_path": saved_img_path,
                },
            })

    elif ext in [".txt", ".md"]:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            raw_text = f.read()
        for idx, chunk in enumerate(chunk_text(raw_text)):
            records.append({
                "id": f"{filename}_c{idx}",
                "text": chunk,
                "metadata": {
                    "source": filename,
                    "file_type": "Text/Markdown",
                    "location": "Document",
                    "image_path": "",
                },
            })

    return records
