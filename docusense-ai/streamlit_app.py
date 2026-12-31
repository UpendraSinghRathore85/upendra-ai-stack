import io
import os
import time
from pathlib import Path

import chromadb
import fitz  # PyMuPDF
import streamlit as st
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer

try:
    from PIL import Image
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False

st.set_page_config(page_title="DocuSense AI — BGE Comparison", layout="wide")

MODEL_CHOICES = [
    "BAAI/bge-small-en-v1.5",
    "BAAI/bge-base-en-v1.5",
    "BAAI/bge-large-en-v1.5",
    "BAAI/bge-m3",
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
]

SUPPORTED_EXTS = {".pdf", ".html", ".htm", ".txt", ".md", ".png", ".jpg", ".jpeg"}

SEED_DOCS = [
    {
        "id": "doc_1",
        "filename": "aws_cloud_certificate.png",
        "file_type": "Certificate Image",
        "source_tag": "OCR Scan",
        "text": "CERTIFICATE OF COMPLETION Awarded to: Upendra Course: AWS Cloud Practitioner Serverless Architecture Completed: December 2026 | Credential ID: AWS-CP-9921",
    },
    {
        "id": "doc_2",
        "filename": "architecture_notes.md",
        "file_type": "Text/Markdown",
        "source_tag": "Markdown",
        "text": "Offline semantic search pipeline using ChromaDB persistent storage, PyMuPDF text extraction, and BAAI bge-small-en-v1.5 embeddings.",
    },
    {
        "id": "doc_3",
        "filename": "quarterly_report_2026.pdf",
        "file_type": "PDF",
        "source_tag": "PDF Extract",
        "text": "Annual summary of cloud infrastructure migrations, local vector database benchmarks, and retrieval latency metrics.",
    },
    {
        "id": "doc_4",
        "filename": "exported_bookmarks.html",
        "file_type": "HTML",
        "source_tag": "HTML Parser",
        "text": "Saved documentation links for Hugging Face SentenceTransformers, BGE-M3 dense retrieval, and Streamlit caching decorators.",
    },
]


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedder(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


@st.cache_resource
def get_chroma_client(persist_dir: str = "./chroma_vault"):
    os.makedirs(persist_dir, exist_ok=True)
    return chromadb.PersistentClient(path=persist_dir)


def sanitize_collection_name(model_name: str) -> str:
    clean = model_name.replace("/", "_").replace("-", "_").replace(".", "_")
    return f"vault_{clean}"[:60]


def format_query(query: str, model_name: str) -> str:
    if "bge" in model_name.lower():
        return f"Represent this sentence for searching relevant passages: {query}"
    return query


def get_collection(model_name: str):
    client = get_chroma_client()
    col_name = sanitize_collection_name(model_name)
    return client.get_or_create_collection(
        name=col_name, metadata={"hnsw:space": "cosine"}
    )


def extract_text_from_bytes(filename: str, raw_bytes: bytes) -> tuple[str, str, str]:
    """Returns (extracted_text, file_type, source_tag) matching DocuSense filters."""
    ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        doc = fitz.open(stream=raw_bytes, filetype="pdf")
        text = "\n".join(page.get_text() for page in doc).strip()
        return text, "PDF", "PDF Extract"

    if ext in {".html", ".htm"}:
        soup = BeautifulSoup(raw_bytes.decode("utf-8", errors="ignore"), "html.parser")
        text = soup.get_text(separator=" ", strip=True)
        return text, "HTML", "HTML Parser"

    if ext in {".txt", ".md"}:
        text = raw_bytes.decode("utf-8", errors="ignore").strip()
        return text, "Text/Markdown", "Markdown" if ext == ".md" else "Plain Text"

    if ext in {".png", ".jpg", ".jpeg"}:
        if OCR_AVAILABLE:
            img = Image.open(io.BytesIO(raw_bytes))
            text = pytesseract.image_to_string(img).strip()
            return text, "Certificate Image", "OCR Scan"
        return "", "Certificate Image", "OCR Unavailable"

    return "", "Text/Markdown", "Unknown"


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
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

def index_file_payloads(
    model_names: list[str], file_items: list[tuple[str, bytes]]
) -> tuple[int, int]:
    """Indexes a list of (filename, raw_bytes) across all selected models."""
    indexed_files = 0
    total_chunks = 0

    for filename, raw_bytes in file_items:
        text, ftype, stag = extract_text_from_bytes(filename, raw_bytes)
        chunks = chunk_text(text)
        if not chunks:
            continue

        indexed_files += 1
        total_chunks += len(chunks)

        for m_name in model_names:
            collection = get_collection(m_name)
            embedder = get_embedder(m_name)
            vecs = embedder.encode(chunks, normalize_embeddings=True).tolist()
            ids = [f"{filename}_chunk_{i}" for i in range(len(chunks))]
            metas = [
                {"filename": filename, "file_type": ftype, "source_tag": stag}
                for _ in chunks
            ]
            collection.upsert(ids=ids, embeddings=vecs, documents=chunks, metadatas=metas)

    return indexed_files, total_chunks


def index_single_chunk(
    model_names: list[str], filename: str, text: str, file_type: str, source_tag: str
) -> None:
    for m_name in model_names:
        collection = get_collection(m_name)
        embedder = get_embedder(m_name)
        vec = embedder.encode(text, normalize_embeddings=True).tolist()
        doc_id = f"{filename}_{collection.count() + 1}"
        collection.upsert(
            ids=[doc_id],
            embeddings=[vec],
            documents=[text],
            metadatas=[
                {
                    "filename": filename,
                    "file_type": file_type,
                    "source_tag": source_tag,
                }
            ],
        )


def seed_sample_vaults(model_names: list[str]) -> None:
    texts = [d["text"] for d in SEED_DOCS]
    ids = [d["id"] for d in SEED_DOCS]
    metadatas = [
        {
            "filename": d["filename"],
            "file_type": d["file_type"],
            "source_tag": d["source_tag"],
        }
        for d in SEED_DOCS
    ]

    for m_name in model_names:
        collection = get_collection(m_name)
        embedder = get_embedder(m_name)
        vecs = embedder.encode(texts, normalize_embeddings=True).tolist()
        collection.upsert(
            ids=ids,
            embeddings=vecs,
            documents=texts,
            metadatas=metadatas,
        )


def search_vault(
    model_name: str, query_text: str, file_filter: str, max_results: int
) -> dict:
    collection = get_collection(model_name)
    col_name = sanitize_collection_name(model_name)
    chunk_count = collection.count()

    if chunk_count == 0:
        return {
            "collection_name": col_name,
            "chunk_count": 0,
            "elapsed_ms": 0.0,
            "matches": [],
        }

    embedder = get_embedder(model_name)
    t0 = time.perf_counter()
    q_vec = embedder.encode(
        format_query(query_text, model_name), normalize_embeddings=True
    ).tolist()

    where_clause = None if file_filter == "All" else {"file_type": file_filter}
    n_res = min(max_results, chunk_count)

    results = collection.query(
        query_embeddings=[q_vec],
        n_results=n_res,
        where=where_clause,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    matches = []
    for doc, meta, dist in zip(docs, metas, dists):
        match_pct = max(0.0, (1.0 - dist) * 100)
        matches.append(
            {
                "filename": meta.get("filename", "unknown"),
                "file_type": meta.get("file_type", "File"),
                "source_tag": meta.get("source_tag", ""),
                "match_pct": match_pct,
                "text": doc,
            }
        )

    return {
        "collection_name": col_name,
        "chunk_count": chunk_count,
        "elapsed_ms": elapsed_ms,
        "matches": matches,
    }


# --- Custom CSS matching DocuSense AI ---
st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #0b1938 0%, #163269 100%);
        padding: 1.75rem 2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 14px rgba(11, 25, 56, 0.15);
    }
    .hero-badge {
        display: inline-block;
        background-color: rgba(16, 185, 129, 0.18);
        color: #6ee7b7;
        border: 1px solid rgba(110, 231, 183, 0.35);
        padding: 0.2rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.6rem;
    }
    .hero-title { font-size: 1.85rem; font-weight: 700; margin: 0; line-height: 1.2; }
    .hero-subtitle { font-size: 0.95rem; color: #cbd5e1; margin-top: 0.35rem; margin-bottom: 0; }
    .section-pill {
        display: inline-block;
        background-color: #eef2ff;
        color: #3730a3;
        padding: 0.25rem 0.75rem;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 0.4rem;
    }
    .result-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #4f46e5;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
    }
    .result-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.45rem;
    }
    .file-tag {
        background-color: #e0e7ff;
        color: #3730a3;
        padding: 0.15rem 0.55rem;
        border-radius: 5px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-left: 0.4rem;
    }
    .ocr-tag {
        background-color: #f1f5f9;
        color: #475569;
        padding: 0.15rem 0.55rem;
        border-radius: 5px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-left: 0.3rem;
    }
    .match-badge {
        background-color: #ecfdf5;
        color: #059669;
        font-weight: 700;
        font-size: 0.82rem;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
    }
    .snippet-text { color: #334155; font-size: 0.92rem; line-height: 1.45; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Hero Banner ---
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-badge">🔒 100% Local • Air-Gapped • Zero Cloud</div>
        <h1 class="hero-title">DocuSense AI</h1>
        <p class="hero-subtitle">100% Local. Offline Intelligence & Embedding Comparison for Your Personal Files.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Navigation Tabs ---
tab_search, tab_ingest = st.tabs(
    ["🔍 Search & Fetch Info", "⚙️ Ingestion, Embeddings & Storage"]
)

# =========================================================
# TAB 2: INGESTION, EMBEDDINGS & STORAGE
# =========================================================
with tab_ingest:
    st.markdown('<div class="section-pill">Model Comparison Setup</div>', unsafe_allow_html=True)
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        model_a_name = st.selectbox("Primary Vault Model (Model A)", MODEL_CHOICES, index=0)
    with col_m2:
        model_b_name = st.selectbox("Comparison Vault Model (Model B)", MODEL_CHOICES, index=4)

    st.divider()
    st.markdown('<div class="section-pill">Index Multiple Files or a Local Folder into Both Vaults</div>', unsafe_allow_html=True)

    source_mode = st.radio(
        "Ingestion Source",
        ["📂 Select Multiple Files", "🗂️ Scan Local Folder Path", "✏️ Manual Single Chunk"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if source_mode == "📂 Select Multiple Files":
        uploaded_files = st.file_uploader(
            "Drag and drop or select multiple PDFs, HTML, Markdown, TXT, or Certificate Images",
            type=["pdf", "html", "htm", "md", "txt", "png", "jpg", "jpeg"],
            accept_multiple_files=True,
        )
        if st.button("⚡ Index Selected Files into Both Vaults", type="primary"):
            if not uploaded_files:
                st.warning("Select at least one file first.")
            else:
                with st.spinner(f"Extracting & embedding {len(uploaded_files)} file(s)..."):
                    payloads = [(f.name, f.read()) for f in uploaded_files]
                    f_count, c_count = index_file_payloads([model_a_name, model_b_name], payloads)
                st.success(f"Indexed {c_count} chunks from {f_count} file(s) into both model collections.")

    elif source_mode == "🗂️ Scan Local Folder Path":
        col_f1, col_f2 = st.columns([3, 1])
        with col_f1:
            folder_path = st.text_input(
                "Local Folder Path",
                value=os.path.abspath("./my_documents"),
                help="Enter the full path to a local folder on your machine.",
            )
        with col_f2:
            st.markdown("<div style='height: 1.85rem;'></div>", unsafe_allow_html=True)
            recursive_scan = st.checkbox("Include subfolders", value=True)

        if st.button("⚡ Scan & Index Folder into Both Vaults", type="primary"):
            target_dir = Path(folder_path).expanduser()
            if not target_dir.is_dir():
                st.error(f"Folder not found: {target_dir}")
            else:
                pattern = "**/*" if recursive_scan else "*"
                matched_paths = [
                    p for p in target_dir.glob(pattern)
                    if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
                ]
                if not matched_paths:
                    st.warning("No supported files (.pdf, .html, .md, .txt, .png, .jpg) found in that folder.")
                else:
                    with st.spinner(f"Indexing {len(matched_paths)} file(s) from {target_dir.name}..."):
                        payloads = [(p.name, p.read_bytes()) for p in matched_paths]
                        f_count, c_count = index_file_payloads([model_a_name, model_b_name], payloads)
                    st.success(f"Indexed {c_count} chunks from {f_count} file(s) into both model collections.")

    else:
        col_up1, col_up2 = st.columns([2, 1])
        with col_up1:
            new_filename = st.text_input("Filename", value="aws_cloud_certificate.png")
            new_text = st.text_area(
                "Extracted Text / Chunk Content",
                value=SEED_DOCS[0]["text"],
                height=110,
            )
        with col_up2:
            new_ftype = st.selectbox(
                "File Type", ["PDF", "HTML", "Certificate Image", "Text/Markdown"], index=2
            )
            new_tag = st.text_input("Extraction Tag", value="OCR Scan")

        if st.button("⚡ Index Single Chunk", type="primary"):
            index_single_chunk(
                [model_a_name, model_b_name], new_filename, new_text, new_ftype, new_tag
            )
            st.success("Indexed chunk into both model collections.")

    st.divider()
    if st.button("📦 Seed Sample Vaults (Both Models)"):
        seed_sample_vaults([model_a_name, model_b_name])
        st.success("Seeded sample documents into both ChromaDB collections.")

# =========================================================
# TAB 1: SEARCH & FETCH INFO (SIDE-BY-SIDE COMPARISON)
# =========================================================
with tab_search:
    q_col, btn_col = st.columns([4, 1])
    with q_col:
        st.markdown('<div class="section-pill">Ask a Question or Search by Meaning</div>', unsafe_allow_html=True)
        query_text = st.text_input(
            "Search Query",
            value="my certificates in 2026",
            label_visibility="collapsed",
        )
    with btn_col:
        st.markdown("<div style='height: 1.9rem;'></div>", unsafe_allow_html=True)
        st.button("🔎 Search Vault", type="primary", use_container_width=True)

    f_col, k_col = st.columns([4, 1])
    with f_col:
        st.markdown('<div class="section-pill">Filter by File Type</div>', unsafe_allow_html=True)
        file_filter = st.radio(
            "File Type",
            options=["All", "PDF", "HTML", "Certificate Image", "Text/Markdown"],
            horizontal=True,
            label_visibility="collapsed",
        )
    with k_col:
        st.markdown('<div class="section-pill">Max Results</div>', unsafe_allow_html=True)
        max_results = st.slider(
            "Max Results", min_value=1, max_value=10, value=3, label_visibility="collapsed"
        )

    def render_results_column(m_name: str):
        res = search_vault(m_name, query_text, file_filter, max_results)
        st.markdown(
            f"**Active Vault:** 🟤 Collection `{res['collection_name']}`: **{res['chunk_count']}** indexed chunks"
        )

        if res["chunk_count"] == 0:
            st.info(
                "Vault is empty. Go to **Ingestion, Embeddings & Storage** and click **Seed Sample Vaults**."
            )
            return []

        matches = res["matches"]
        st.markdown(
            f"🎯 Found **{len(matches)}** relevant match(es) in **{res['elapsed_ms']:.1f} ms**"
        )

        for idx, item in enumerate(matches, start=1):
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-header">
                        <div>
                            <strong>#{idx} {item['filename']}</strong>
                            <span class="file-tag">{item['file_type']}</span>
                            <span class="ocr-tag">{item['source_tag']}</span>
                        </div>
                        <span class="match-badge">Match: {item['match_pct']:.1f}%</span>
                    </div>
                    <div class="snippet-text">"{item['text']}"</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        return matches

    st.divider()

    comp_a, comp_b = st.columns(2)
    with comp_a:
        st.subheader(f"Model A: {model_a_name.split('/')[-1]}")
        matches_a = render_results_column(model_a_name)

    with comp_b:
        st.subheader(f"Model B: {model_b_name.split('/')[-1]}")
        matches_b = render_results_column(model_b_name)

    with st.expander("🖼️ Matched Certificate & Document Previews", expanded=False):
        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.caption(f"Previews for {model_a_name}")
            for item in matches_a:
                st.write(f"**{item['filename']}** ({item['file_type']})")
                st.code(item["text"], language=None)
        with p_col2:
            st.caption(f"Previews for {model_b_name}")
            for item in matches_b:
                st.write(f"**{item['filename']}** ({item['file_type']})")
                st.code(item["text"], language=None)
