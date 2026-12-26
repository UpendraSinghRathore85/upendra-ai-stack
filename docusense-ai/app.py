"""Gradio 6 local frontend for DocuSense AI."""

import html
import os

import gradio as gr

from src.config import EMBED_MODELS, RERANK_MODELS
from src.ingest import process_file
from src.vector_store import (
    add_records,
    get_collection_for_model,
    get_collection_stats,
    search_vault,
)

SUPPORTED_EXTS = [
    ".pdf",
    ".html",
    ".htm",
    ".png",
    ".jpg",
    ".jpeg",
    ".txt",
    ".md",
]

CUSTOM_CSS = """
.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
    color: #ffffff;
    padding: 22px 28px;
    border-radius: 14px;
    margin-bottom: 12px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.15);
}
.hero-banner h1 { margin: 0 0 6px 0; font-size: 1.85rem; font-weight: 700; color: #ffffff !important; }
.hero-banner p { margin: 0; font-size: 1rem; color: #cbd5e1 !important; }
.privacy-pill {
    display: inline-block;
    background: rgba(16, 185, 129, 0.2);
    border: 1px solid #34d399;
    color: #6ee7b7;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-bottom: 8px;
}
.result-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-left: 5px solid #2563eb;
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 12px;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
}
.card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
    flex-wrap: wrap;
    gap: 6px;
}
.badge { padding: 2px 9px; border-radius: 6px; font-size: 0.78rem; font-weight: 600; }
.badge-type { background: #eff6ff; color: #1d4ed8; }
.badge-loc { background: #f1f5f9; color: #475569; }
.badge-score { background: #ecfdf5; color: #047857; }
.badge-shift { background: #fef3c7; color: #b45309; }
.card-snippet { color: #334155; font-size: 0.95rem; line-height: 1.5; margin: 0; }
.empty-state {
    text-align: center;
    padding: 32px 20px;
    background: #f8fafc;
    border: 1px dashed #cbd5e1;
    border-radius: 12px;
    color: #475569;
}
"""


def handle_indexing(files: list | None, embed_label: str) -> tuple[str, str]:
    """Processes uploaded files/folders and indexes supported formats into ChromaDB."""
    embed_id = EMBED_MODELS[embed_label]
    if not files:
        return (
            "⚠️ Please upload at least one supported file or folder.",
            get_collection_stats(embed_id),
        )

    total_chunks = 0
    total_ms = 0.0
    summary = []
    seen_paths = set()

    for file_obj in files:
        if file_obj.name in seen_paths:
            continue
        seen_paths.add(file_obj.name)

        records = process_file(file_obj.name)
        if not records:
            continue
        added, elapsed_ms = add_records(records, embed_id)
        total_chunks += added
        total_ms += elapsed_ms
        summary.append(f"• {os.path.basename(file_obj.name)} ({added} chunks)")

    if not summary:
        return (
            "⚠️ No supported text could be extracted from the selected files.",
            get_collection_stats(embed_id),
        )

    status = (
        f"✅ Indexed {len(summary)} file(s) ({total_chunks} chunks) in {round(total_ms, 1)} ms:\n"
        + "\n".join(summary)
    )
    return status, get_collection_stats(embed_id)


def handle_clear_collection(embed_label: str) -> tuple[str, str, str, list]:
    """Deletes all indexed chunks in the selected model's ChromaDB collection."""
    embed_id = EMBED_MODELS[embed_label]
    col = get_collection_for_model(embed_id)
    existing = col.get()
    if existing["ids"]:
        col.delete(ids=existing["ids"])

    empty_html = (
        "<div class='empty-state'>🗑️ Vault cleared. "
        "Upload and index files to begin searching.</div>"
    )
    return (
        "🗑️ Cleared all indexed chunks from this model's collection.",
        get_collection_stats(embed_id),
        empty_html,
        [],
    )


def _format_search_results(
    matches: list[dict],
    latency_ms: float,
    rerank_id: str | None,
) -> tuple[str, list[tuple[str, str]]]:
    """Renders matched results as styled HTML cards and extracts certificate previews."""
    cards = [
        (
            f"<div style='margin-bottom:10px; color:#475569; font-size:0.9rem;'>"
            f"🎯 Found <strong>{len(matches)}</strong> relevant match(es) in "
            f"<strong>{latency_ms} ms</strong></div>"
        )
    ]
    images: list[tuple[str, str]] = []

    for rank, item in enumerate(matches, start=1):
        meta = item["metadata"]
        source_safe = html.escape(meta["source"])
        type_safe = html.escape(meta["file_type"])
        loc_safe = html.escape(meta["location"])
        snippet_safe = html.escape(item["text"])

        shift_html = ""
        if rerank_id and item.get("initial_rank") and item["initial_rank"] != rank:
            shift_html = (
                f"<span class='badge badge-shift'>"
                f"↑ Promoted from #{item['initial_rank']}</span>"
            )

        cards.append(
            f"""
            <div class="result-card">
                <div class="card-header">
                    <div>
                        <strong style="font-size:1.02rem; color:#0f172a;">#{rank} &nbsp;{source_safe}</strong>
                        &nbsp;<span class="badge badge-type">{type_safe}</span>
                        <span class="badge badge-loc">{loc_safe}</span>
                    </div>
                    <div>
                        {shift_html}
                        <span class="badge badge-score">Match: {item['final_score']}%</span>
                    </div>
                </div>
                <p class="card-snippet">“{snippet_safe}”</p>
            </div>
            """
        )

        img_path = meta.get("image_path", "")
        if img_path and os.path.exists(img_path):
            images.append((img_path, meta["source"]))

    return "\n".join(cards), images


def handle_search(
    query: str,
    embed_label: str,
    rerank_label: str,
    file_filter: str,
    top_k: int | float,
    min_score: float = 15.0,
) -> tuple[str, list[tuple[str, str]]]:
    """Runs semantic search + reranking and filters out low-relevance noise."""
    if not query or not query.strip():
        return (
            "<div class='empty-state'>⚠️ Type a question or concept above to search your vault.</div>",
            [],
        )

    embed_id = EMBED_MODELS[embed_label]
    rerank_id = RERANK_MODELS[rerank_label]
    out = search_vault(
        query=query,
        embed_model_id=embed_id,
        rerank_model_id=rerank_id,
        file_filter=file_filter,
        top_k=int(top_k),
    )

    matches = [m for m in out["results"] if m["final_score"] >= min_score]
    if not matches:
        return (
            f"<div class='empty-state'>"
            f"<strong>No relevant matches found above {int(min_score)}% confidence.</strong><br>"
            f"Try rephrasing your question, indexing more documents, or lowering the "
            f"Relevance Threshold."
            f"</div>",
            [],
        )

    return _format_search_results(matches, out["latency_ms"], rerank_id)


def build_ui() -> gr.Blocks:
    """Constructs and wires the polished Gradio Blocks interface."""
    embed_choices = list(EMBED_MODELS.keys())
    rerank_choices = list(RERANK_MODELS.keys())

    with gr.Blocks(title="DocuSense AI") as demo:
        gr.HTML(
            """
            <div class="hero-banner">
                <div class="privacy-pill">🔒 100% Local • Air-Gapped • Zero Cloud</div>
                <h1>DocuSense AI</h1>
                <p>100% Local. Offline Intelligence for Your Personal Files.</p>
            </div>
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                with gr.Group():
                    gr.Markdown("### 📂 Add Files to Vault")
                    upload_mode = gr.Radio(
                        choices=["Multiple Files", "Entire Folder"],
                        value="Multiple Files",
                        label="Selection Mode",
                    )
                    file_input = gr.File(
                        label="Select Files (Ctrl+A / Ctrl+Click) or Drag & Drop",
                        file_count="multiple",
                        file_types=SUPPORTED_EXTS,
                    )
                    with gr.Row():
                        index_btn = gr.Button(
                            "⚡ Index into Vault", variant="primary", scale=2
                        )
                        clear_btn = gr.Button(
                            "🗑️ Clear Vault", variant="secondary", scale=1
                        )

                    index_status = gr.Textbox(label="Indexing Activity", lines=4, interactive=False)
                    stats_md = gr.Markdown(
                        value=get_collection_stats(EMBED_MODELS[embed_choices[0]])
                    )

                with gr.Accordion("⚙️ AI Engine & Retrieval Settings", open=False):
                    embed_dropdown = gr.Dropdown(
                        choices=embed_choices,
                        value=embed_choices[0],
                        label="Embedding Model (Isolated Collection)",
                    )
                    rerank_dropdown = gr.Dropdown(
                        choices=rerank_choices,
                        value=rerank_choices[1],
                        label="Stage-2 Cross-Encoder Reranker",
                    )
                    min_score_slider = gr.Slider(
                        minimum=0,
                        maximum=80,
                        value=15,
                        step=5,
                        label="Min Confidence Threshold (%) — Hides Irrelevant Matches",
                    )

            with gr.Column(scale=2):
                with gr.Group():
                    query_input = gr.Textbox(
                        label="🔍 Search Your Knowledge Vault by Meaning",
                        placeholder=(
                            "e.g., When did I earn my cloud certification? or "
                            "How to prevent overfitting?"
                        ),
                    )
                    with gr.Row():
                        file_filter = gr.Radio(
                            choices=[
                                "All",
                                "PDF",
                                "HTML",
                                "Certificate Image",
                                "Text/Markdown",
                            ],
                            value="All",
                            label="Filter by File Type",
                        )
                        top_k = gr.Slider(
                            minimum=1, maximum=10, value=3, step=1, label="Max Results"
                        )
                    search_btn = gr.Button(
                        "🚀 Search by Meaning", variant="primary"
                    )
                    results_output = gr.HTML(
                        value="Upload your documents on the left and ask a question above "
                        "to search offline."
                    )
                    cert_gallery = gr.Gallery(
                        label="🖼️ Matched Certificate & Document Previews",
                        columns=3,
                        height="auto",
                    )

                upload_mode.change(
                    fn=lambda mode: gr.update(
                        value=None,
                        file_count="directory" if mode == "Entire Folder" else "multiple",
                        file_types=None if mode == "Entire Folder" else SUPPORTED_EXTS,
                        label=(
                            "Select an Entire Folder"
                            if mode == "Entire Folder"
                            else "Select Files (Ctrl+A / Ctrl+Click) or Drag & Drop"
                        ),
                    ),
                    inputs=[upload_mode],
                    outputs=[file_input],
                )
                embed_dropdown.change(
                    fn=lambda lbl: get_collection_stats(EMBED_MODELS[lbl]),
                    inputs=[embed_dropdown],
                    outputs=[stats_md],
                )
                index_btn.click(
                    fn=handle_indexing,
                    inputs=[file_input, embed_dropdown],
                    outputs=[index_status, stats_md],
                )
                clear_btn.click(
                    fn=handle_clear_collection,
                    inputs=[embed_dropdown],
                    outputs=[index_status, stats_md, results_output, cert_gallery],
                )
                search_btn.click(
                    fn=handle_search,
                    inputs=[
                        query_input,
                        embed_dropdown,
                        rerank_dropdown,
                        file_filter,
                        top_k,
                        min_score_slider,
                    ],
                    outputs=[results_output, cert_gallery],
                )
                query_input.submit(
                    fn=handle_search,
                    inputs=[
                        query_input,
                        embed_dropdown,
                        rerank_dropdown,
                        file_filter,
                        top_k,
                        min_score_slider,
                    ],
                    outputs=[results_output, cert_gallery],
                )
    return demo


if __name__ == "__main__":
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    app = build_ui()
    app.launch(
        server_name="127.0.0.1",
        share=False,
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS,
    )