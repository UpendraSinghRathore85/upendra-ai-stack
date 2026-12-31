import os
import re
import shutil
import unicodedata
import pymupdf
from bs4 import BeautifulSoup
from rapidocr_onnxruntime import RapidOCR
from wordsegment import load as load_wordsegment, segment
from src.config import VAULT_IMAGES_DIR, CHUNK_SIZE, CHUNK_OVERLAP

ocr_engine = RapidOCR()
load_wordsegment()
os.makedirs(VAULT_IMAGES_DIR, exist_ok=True)


def normalize_ocr_text(text: str) -> str:
    """
    Cleans noisy OCR text before chunking:
      1. NFKC Unicode normalization (fixes ligatures like 'ﬁ' and smart quotes).
      2. Rejoins words hyphenated across line breaks ('architec-\\nture' -> 'architecture').
      3. Splits camelCase boundaries ('AWSCloud' -> 'AWS Cloud').
      4. Repairs broken spaces inside words ('Se rverless' -> 'Serverless').
      5. Segments long fused tokens ('CERTIFICATEOFCOMPLETION' -> 'CERTIFICATE OF COMPLETION')
         while preserving short acronyms ('AWS', 'HTML').
      6. Collapses extra whitespace into single spaces.
    """
    if not text or not text.strip():
        return ""

    # 1. Standardize Unicode characters
    text = unicodedata.normalize("NFKC", text)

    # 2. Rejoin hyphenated line breaks
    text = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", text)

    # 3. Split camelCase ('cloudDeploy' -> 'cloud Deploy') AND AcronymWord ('AWSCloud' -> 'AWS Cloud')
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", text)

    # 4. Fix broken spaces inside words (e.g., "Se rverless" -> "Serverless")
    def _fix_split_words(match: re.Match) -> str:
        part1, part2 = match.group(1), match.group(2)
        combined = part1 + part2
        if len(segment(combined.lower())) == 1:
            return combined
        return f"{part1} {part2}"

    text = re.sub(r"\b([A-Za-z]{1,3})\s+([A-Za-z]{3,})\b", _fix_split_words, text)

    # 5. Segment long fused all-caps or unbroken words (>10 chars)
    def _split_fused_tokens(match: re.Match) -> str:
        token = match.group(0)
        words = segment(token.lower())
        if len(words) > 1:
            joined = " ".join(words)
            return joined.upper() if token.isupper() else joined
        return token

    text = re.sub(r"\b[A-Za-z]{11,}\b", _split_fused_tokens, text)

    # 6. Collapse repeated whitespace/newlines
    return " ".join(text.split())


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
            raw_page_text = page.get_text("text")
            # Fallback to RapidOCR if the PDF page is a scanned image with no text
            if not raw_page_text.strip():
                pix = page.get_pixmap(dpi=200)
                ocr_result, _ = ocr_engine(pix.tobytes("png"))
                raw_page_text = " ".join([line[1] for line in ocr_result]) if ocr_result else ""

            clean_page_text = normalize_ocr_text(raw_page_text)
            for idx, chunk in enumerate(chunk_text(clean_page_text)):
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
        raw_ocr_text = " ".join([line[1] for line in ocr_result]) if ocr_result else ""
        full_text = normalize_ocr_text(raw_ocr_text)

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
