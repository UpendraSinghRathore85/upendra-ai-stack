"""Gradio 6 two-tab local frontend for DocuSense AI."""

import html
import os
from pathlib import Path
import gradio as gr
from src.config import EMBED_MODELS, RERANK_MODELS
from src.ingest import process_file
from src.vector_store import (
    add_records,
    get_collection_for_model,
    get_collection_stats,
    search_vault,
)

SUPPORTED_EXTS = [".pdf", ".html", ".htm", ".png", ".jpg", ".jpeg", ".txt", ".md"]
LOGO_PATH = Path(__file__).parent / "assets" / "docusense-logo.svg"

CUSTOM_CSS = """
.hero-banner {
    position: relative;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 24px;
    background: radial-gradient(ellipse at 82% 0%, rgba(56, 189, 248, 0.22), transparent 36%),
                linear-gradient(125deg, #101a35 0%, #172554 58%, #1e3a8a 100%);
    color: #ffffff;
    padding: 26px 30px;
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 20px;
    margin-bottom: 20px;
    box-shadow: 0 14px 32px rgba(15, 23, 42, 0.16);
}
.brand-lockup { display: flex; align-items: center; gap: 17px; min-width: 0; }
.brand-logo { flex: 0 0 64px; width: 64px; height: 64px; }
.brand-logo svg { display: block; width: 100%; height: 100%; }
.brand-eyebrow { margin-bottom: 4px; color: #a5f3fc; font-size: 0.7rem; font-weight: 700; letter-spacing: 0.14em; }
.hero-banner h1 { margin: 0 0 5px 0; font-size: 2rem; line-height: 1.12; font-weight: 750; color: #ffffff !important; }
.hero-banner h1 span { color: #67e8f9; }
.hero-banner p { margin: 0; font-size: 0.98rem; color: #cbd5e1 !important; }
.privacy-pill {
    display: flex;
    align-items: center;
    gap: 10px;
    max-width: 250px;
    padding: 11px 15px;
    border: 1px solid rgba(110, 231, 183, 0.35);
    border-radius: 14px;
    background: rgba(16, 185, 129, 0.12);
    color: #d1fae5;
    font-size: 0.78rem;
    font-weight: 650;
    line-height: 1.4;
}
.privacy-copy { color: #d1fae5 !important; }
.privacy-dot { flex: 0 0 9px; width: 9px; height: 9px; border-radius: 50%; background: #34d399; box-shadow: 0 0 12px rgba(52, 211, 153, 0.8); }
.privacy-copy strong { display: block; color: #a7f3d0 !important; font-size: 0.72rem; font-weight: 500; }
.section-intro { margin: 2px 0 12px; color: #64748b; font-size: 0.96rem; }
.how-it-works {
    padding: 16px !important;
    border: 1px solid #dbeafe;
    border-radius: 14px;
    background: linear-gradient(180deg, #f8fafc 0%, #eff6ff 100%);
}
.how-it-works h3 { margin-top: 0; color: #0f172a; }
.how-it-works ol { padding-left: 1.2rem; }
.how-it-works li { margin: 0 0 12px; color: #334155; line-height: 1.45; }
.how-it-works p { color: #475569; }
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
@media (max-width: 700px) {
    .hero-banner { align-items: flex-start; flex-direction: column; padding: 22px; }
    .brand-logo { flex-basis: 54px; width: 54px; height: 54px; }
    .hero-banner h1 { font-size: 1.7rem; }
    .privacy-pill { max-width: none; }
}
"""


def handle_indexing(files: list | None, embed_label: str) -> tuple[str, str]:
    """Processes uploaded files/folders and indexes supported formats into ChromaDB."""
    embed_id = EMBED_MODELS[embed_label]
    if not files:
        return "⚠️ Please upload at least one supported file or folder.", get_collection_stats(embed_id)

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
        return "⚠️ No supported text could be extracted from the selected files.", get_collection_stats(embed_id)

    status = (
        f"✅ Indexed {len(summary)} file(s) ({total_chunks} chunks) in {round(total_ms, 1)} ms:\n"
        + "\n".join(summary)
    )
    return status, get_collection_stats(embed_id)


def handle_clear_collection(embed_label: str) -> tuple[str, str, str, dict]:
    """Deletes all indexed chunks in the selected model's ChromaDB collection."""
    embed_id = EMBED_MODELS[embed_label]
    col = get_collection_for_model(embed_id)
    existing = col.get()
    if existing["ids"]:
        col.delete(ids=existing["ids"])

    empty_html = "<div class='empty-state'>🗑️ Vault cleared. Switch to the Ingestion tab to index files.</div>"
    return (
        "🗑️ Cleared all indexed chunks from this model's collection.",
        get_collection_stats(embed_id),
        empty_html,
        gr.update(value=[], visible=False),
    )


def _format_search_results(
    matches: list[dict],
    latency_ms: float,
    rerank_id: str | None,
) -> tuple[str, dict]:
    """Renders matched results as styled HTML cards and updates certificate gallery visibility."""
    cards = [
        f"<div style='margin-bottom:10px; color:#475569; font-size:0.9rem;'>"
        f"🎯 Found <strong>{len(matches)}</strong> relevant match(es) in <strong>{latency_ms} ms</strong></div>"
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
            shift_html = f"<span class='badge badge-shift'>↑ Promoted from #{item['initial_rank']}</span>"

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

    gallery_update = gr.update(value=images, visible=bool(images))
    return "\n".join(cards), gallery_update


def handle_search(
    query: str,
    embed_label: str,
    rerank_label: str,
    file_filter: str,
    top_k: int | float,
    min_score: float = 15.0,
) -> tuple[str, dict]:
    """Runs semantic search + reranking and filters out low-relevance noise."""
    if not query or not query.strip():
        return (
            "<div class='empty-state'>⚠️ Type a question or concept above to search your vault.</div>",
            gr.update(value=[], visible=False),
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
            f"Try rephrasing your question, indexing files in the <b>Ingestion &amp; Settings</b> tab, "
            f"or lowering the confidence threshold."
            f"</div>",
            gr.update(value=[], visible=False),
        )

    return _format_search_results(matches, out["latency_ms"], rerank_id)

def build_ui() -> gr.Blocks:
    """Constructs the two-tab Gradio 6 Blocks interface."""
    embed_choices = list(EMBED_MODELS.keys())
    rerank_choices = list(RERANK_MODELS.keys())
    default_stats = get_collection_stats(EMBED_MODELS[embed_choices[0]])
    logo_svg = LOGO_PATH.read_text(encoding="utf-8")

    with gr.Blocks(title="DocuSense AI") as demo:
        with gr.Sidebar(label="How it works", position="left", open=True, width=285):
            gr.Markdown(
                """
                ### 🧭 How it works

                1. **Add files:** Add PDFs, web pages, notes, or scanned images.
                2. **Build your library:** Choose an embedding model and select **Add files to my library**.
                3. **Ask a question:** Search in your own words, then refine by file type or result ranking.

                ---

                ### Quick tips

                - Search with the same embedding model used to index your files.
                - Lower the minimum match confidence to see more possible matches.
                - OCR, search, and ranking run locally; model files may download the first time.
                """,
                elem_classes=["how-it-works"],
            )

        gr.HTML(
            f"""
            <div class="hero-banner">
                <div class="brand-lockup">
                    <div class="brand-logo">{logo_svg}</div>
                    <div>
                        <div class="brand-eyebrow">YOUR PRIVATE KNOWLEDGE LIBRARY</div>
                        <h1>DocuSense<span> AI </span></h1>
                        <p>Find the answers hiding in your documents.</p>
                    </div>
                </div>
                <div class="privacy-pill">
                    <span class="privacy-dot"></span>
                    <span class="privacy-copy">Private by design<strong>Your files stay on this device</strong></span>
                </div>
            </div>
            """
        )

        with gr.Tabs():
            with gr.Tab("🔎 Search your library"):
                gr.Markdown("### What would you like to find?")
                gr.Markdown(
                    "Ask in your own words. DocuSense searches your indexed files for relevant answers.",
                    elem_classes=["section-intro"],
                )
                with gr.Group():
                    with gr.Row():
                        query_input = gr.Textbox(
                            label="Your question",
                            placeholder="e.g. When did I earn my cloud certification?",
                            scale=4,
                        )
                        search_btn = gr.Button("🔎 Search my library", variant="primary", scale=1)

                    gr.Examples(
                        examples=[
                            ["When did I earn my cloud certification?"],
                            ["What does my study guide say about overfitting?"],
                            ["Summarize the key ideas in my saved articles."],
                        ],
                        inputs=query_input,
                        label="Try asking",
                    )

                    with gr.Row():
                        file_filter = gr.Radio(
                            choices=["All", "PDF", "HTML", "Certificate Image", "Text/Markdown"],
                            value="All",
                            label="Search in",
                            scale=3,
                        )
                        top_k = gr.Slider(
                            minimum=1,
                            maximum=10,
                            value=3,
                            step=1,
                            label="Number of results",
                            scale=1,
                        )

                active_vault_banner = gr.Markdown(value=f"**Searching in:** {default_stats}")
                results_output = gr.HTML(
                    value="<div class='empty-state'>Your answers will appear here. Add a few files to your library to get started.</div>"
                )
                cert_gallery = gr.Gallery(
                    label="Matched image previews",
                    columns=3,
                    height="auto",
                    visible=False,
                )

            with gr.Tab("📚 Add & manage files"):
                gr.Markdown("### Build your private library")
                gr.Markdown(
                    "Add documents to make them searchable. Files are processed and stored locally on this device.",
                    elem_classes=["section-intro"],
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("#### 1. Choose what to add")
                        upload_mode = gr.Radio(
                            choices=["Multiple Files", "Entire Folder"],
                            value="Multiple Files",
                            label="Choose files or a folder",
                        )
                        file_input = gr.File(
                            label="Drop files here or browse",
                            file_count="multiple",
                            file_types=SUPPORTED_EXTS,
                        )
                        gr.Markdown(
                            "Supported: PDF, HTML, Markdown, text, and PNG/JPG images.",
                            elem_classes=["section-intro"],
                        )
                        with gr.Row():
                            index_btn = gr.Button("Add files to my library", variant="primary", scale=2)
                            clear_btn = gr.Button("Clear library", variant="secondary", scale=1)
                        index_status = gr.Textbox(
                            label="Indexing status",
                            lines=5,
                            interactive=False,
                        )

                    with gr.Column(scale=1):
                        gr.Markdown("#### 2. Search quality")
                        embed_dropdown = gr.Dropdown(
                            choices=embed_choices,
                            value=embed_choices[0],
                            label="Embedding model",
                            info="Different models keep separate libraries.",
                        )
                        rerank_dropdown = gr.Dropdown(
                            choices=rerank_choices,
                            value=rerank_choices[1],
                            label="Result ranking",
                            info="Reranking can improve the order of search results.",
                        )
                        min_score_slider = gr.Slider(
                            minimum=0,
                            maximum=80,
                            value=15,
                            step=5,
                            label="Minimum match confidence",
                            info="Raise this to hide weaker matches; lower it to see more results.",
                        )
                        stats_md = gr.Markdown(value=default_stats)

        def _sync_stats(lbl: str) -> tuple[str, str]:
            stats = get_collection_stats(EMBED_MODELS[lbl])
            return stats, f"**Searching in:** {stats}"

        upload_mode.change(
            fn=lambda mode: gr.update(
                value=None,
                file_count="directory" if mode == "Entire Folder" else "multiple",
                file_types=None if mode == "Entire Folder" else SUPPORTED_EXTS,
                label="Select an Entire Folder" if mode == "Entire Folder" else "Select Files (Ctrl+A / Ctrl+Click) or Drag & Drop",
            ),
            inputs=[upload_mode],
            outputs=[file_input],
        )
        embed_dropdown.change(
            fn=_sync_stats,
            inputs=[embed_dropdown],
            outputs=[stats_md, active_vault_banner],
        )
        index_btn.click(
            fn=lambda files, lbl: (*handle_indexing(files, lbl), f"**Searching in:** {get_collection_stats(EMBED_MODELS[lbl])}"),
            inputs=[file_input, embed_dropdown],
            outputs=[index_status, stats_md, active_vault_banner],
        )
        clear_btn.click(
            fn=lambda lbl: (*handle_clear_collection(lbl), f"**Searching in:** {get_collection_stats(EMBED_MODELS[lbl])}"),
            inputs=[embed_dropdown],
            outputs=[index_status, stats_md, results_output, cert_gallery, active_vault_banner],
        )
        search_btn.click(
            fn=handle_search,
            inputs=[query_input, embed_dropdown, rerank_dropdown, file_filter, top_k, min_score_slider],
            outputs=[results_output, cert_gallery],
        )
        query_input.submit(
            fn=handle_search,
            inputs=[query_input, embed_dropdown, rerank_dropdown, file_filter, top_k, min_score_slider],
            outputs=[results_output, cert_gallery],
        )

    return demo


if __name__ == "__main__":
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    app = build_ui()
    app.launch(
        server_name="127.0.0.1",
        share=False,
        inbrowser=True,
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS,
    )
