import uuid
import streamlit as st
from PIL import Image

from src.embedder import ImageEmbedder
from src.vector_store import ImageVectorStore
from src.classifier import VectorImageClassifier

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Zero-Shot Image Classifier",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CUSTOM STYLING ---
st.markdown(
    """
    <style>
    /* Clean header spacing & gradient title */
    .main-header {
        background: linear-gradient(90deg, #1E293B 0%, #0F172A 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        border: 1px solid #334155;
        margin-bottom: 1.5rem;
    }
    .main-header h1 {
        color: #F8FAFC;
        margin: 0;
        font-size: 1.9rem;
        font-weight: 700;
    }
    .main-header p {
        color: #94A3B8;
        margin: 0.5rem 0 0 0;
        font-size: 1rem;
        line-height: 1.5;
    }
    /* Styled prediction banner */
    .prediction-card {
        background-color: #0F172A;
        border-left: 5px solid #38BDF8;
        padding: 1.25rem 1.5rem;
        border-radius: 8px;
        margin-top: 1rem;
    }
    .prediction-label {
        color: #94A3B8;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .prediction-value {
        color: #F8FAFC;
        font-size: 1.6rem;
        font-weight: 700;
        margin-top: 0.2rem;
    }
    /* Make primary buttons pop */
    div.stButton > button[kind="primary"] {
        width: 100%;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.6rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- LOAD MODELS & DB ---
@st.cache_resource
def load_resources():
    embedder = ImageEmbedder()
    store = ImageVectorStore()
    classifier = VectorImageClassifier(embedder=embedder, vector_store=store)
    return embedder, store, classifier

embedder, store, classifier = load_resources()

# --- SIDEBAR: SYSTEM OVERVIEW ---
with st.sidebar:
    st.markdown("### 📊 Vector Store Status")
    try:
        total_items = store.collection.count()
    except Exception:
        total_items = "Active"

    st.metric(label="Indexed Embeddings", value=total_items)
    st.divider()
    st.markdown("### ⚙️ How It Works")
    st.caption(
        "1. **Generate & Index:** Store labeled reference-image embeddings in ChromaDB.\n\n"
        "2. **Classify:** Match a query-image embedding to its nearest references and predict by majority vote. No text prompts are used."
    )

# --- HERO HEADER ---
st.markdown(
    """
    <div class="main-header">
        <h1>🔍 Zero-Shot Image Classifier</h1>
        <p>
            Add image categories without retraining: index labeled reference images, then classify
            query images by nearest-neighbor voting. Unlike text-prompt zero-shot classification,
            this app requires reference-image examples.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- MAIN TABS ---
tab1, tab2 = st.tabs(["📥 Generate & Index Embedding", "🎯 Classify Image"])

# ==========================================
# TAB 1: GENERATE & SAVE EMBEDDING
# ==========================================
with tab1:
    col_input, col_preview = st.columns([1.1, 1], gap="large")

    with col_input:
        with st.container(border=True):
            st.subheader("1. Upload & Label Reference")
            st.caption("Add a new labeled image to your local ChromaDB vector index.")

            new_img_file = st.file_uploader(
                "Choose an image file",
                type=["png", "jpg", "jpeg"],
                key="embed_uploader",
            )
            new_label = st.text_input(
                "Class / Category Label",
                placeholder="e.g., Golden Retriever, Invoice, Sneaker...",
            )

            save_clicked = st.button(
                "Generate & Save Embedding",
                type="primary",
                disabled=not (new_img_file and new_label.strip()),
            )

    with col_preview:
        with st.container(border=True):
            st.subheader("2. Preview & Vector Output")
            if new_img_file:
                ref_img = Image.open(new_img_file).convert("RGB")
                st.image(ref_img, caption=f"File: {new_img_file.name}")

                if save_clicked and new_label.strip():
                    with st.spinner("Extracting features & indexing in ChromaDB..."):
                        vec = embedder.embed_image(ref_img)
                        record_id = f"custom_{uuid.uuid4().hex[:8]}"
                        store.add_images(
                            ids=[record_id],
                            embeddings=[vec],
                            labels=[new_label.strip()],
                        )

                    st.toast(f"Indexed '{new_label.strip()}'!", icon="✅")
                    st.success(f"Saved under **{new_label.strip()}** (ID: `{record_id}`)")

                    with st.expander("Inspect Embedding Vector"):
                        st.caption(f"Dimensions: **{len(vec)}** | Preview (first 8 values):")
                        st.code([round(float(x), 4) for x in vec[:8]], language="python")
            else:
                st.info("Upload an image on the left to preview it and inspect its vector embedding.")

# ==========================================
# TAB 2: CLASSIFY IMAGE
# ==========================================
with tab2:
    col_query, col_result = st.columns([1.1, 1], gap="large")

    with col_query:
        with st.container(border=True):
            st.subheader("1. Upload Query Image")
            st.caption("Compare a query image with labeled reference images in your local ChromaDB index.")

            query_img_file = st.file_uploader(
                "Choose an image to classify",
                type=["png", "jpg", "jpeg"],
                key="classify_uploader",
            )

            classify_clicked = st.button(
                "Run Classification",
                type="primary",
                disabled=not query_img_file,
            )

    with col_result:
        with st.container(border=True):
            st.subheader("2. Classification Result")
            if query_img_file:
                query_img = Image.open(query_img_file).convert("RGB")
                st.image(query_img, caption=f"Query: {query_img_file.name}")

                if classify_clicked:
                    with st.spinner("Computing similarity against stored embeddings..."):
                        prediction = classifier.predict(query_img)

                    if isinstance(prediction, dict):
                        pred_label = prediction.get("label") or prediction.get("predicted_label") or str(prediction)
                        score = prediction.get("confidence") or prediction.get("score")
                    else:
                        pred_label = str(prediction)
                        score = None

                    st.markdown(
                        f"""
                        <div class="prediction-card">
                            <div class="prediction-label">Predicted Class</div>
                            <div class="prediction-value">{pred_label}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if score is not None:
                        st.metric("Neighbor Vote Agreement", f"{float(score):.2%}")
            else:
                st.info("Upload a query image on the left and click **Run Classification** to see results.")
