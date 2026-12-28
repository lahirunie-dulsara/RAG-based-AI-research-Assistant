"""Streamlit interface for ResearchMate AI."""

from __future__ import annotations

import logging
import uuid
from dataclasses import replace
from html import escape
from typing import Any

import pandas as pd
import streamlit as st

from researchmate.config import ConfigurationError, Settings, get_settings
from researchmate.graphs.main_graph import GraphRuntime
from researchmate.ingestion.indexing import IndexingService
from researchmate.ingestion.paper_service import PaperService
from researchmate.schemas.papers import PaperRecord, PaperStatus
from researchmate.services.llm_service import configure_langsmith

logger = logging.getLogger("researchmate.ui")

st.set_page_config(
    page_title="ResearchMate AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #f5f7fb; color: #17233b; }
    .main .block-container { max-width: 1320px; padding-top: 2.3rem; padding-bottom: 4rem; }
    [data-testid="stSidebar"] { background: #14213b; border-right: 1px solid #202d48; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] * { color: #f4f7ff; }
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] * { color: #d8e1f3; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label,
    [data-testid="stSidebar"] [data-testid="stRadio"] label * { color: #f4f7ff; }
    .rm-brand { padding: .65rem .15rem 1.25rem; }
    .rm-brand h2 { color: #ffffff; font-size: 1.25rem; letter-spacing: -.02em; margin: .2rem 0; }
    .rm-brand p { color: #acb9d0; font-size: .88rem; margin: .2rem 0 0; }
    [data-testid="stSidebar"] .rm-brand p { color: #acb9d0; }
    .rm-brand-mark { display: inline-grid; place-items: center; width: 2rem; height: 2rem;
        background: #4f46e5; color: white; border-radius: .7rem; margin-right: .45rem; }
    .rm-header { margin: .1rem 0 1.5rem; }
    .rm-eyebrow { color: #4f46e5; text-transform: uppercase; font-size: .73rem;
        letter-spacing: .11em; font-weight: 750; margin-bottom: .4rem; }
    .rm-header h1 { color: #17233b; font-size: 2.05rem; letter-spacing: -.04em; margin: 0; }
    .rm-header p { color: #62718a; font-size: 1rem; margin: .4rem 0 0; }
    div[data-testid="stMetric"] { background: #fff; border: 1px solid #e5eaf2;
        padding: 1rem 1.1rem; border-radius: 14px; box-shadow: 0 2px 8px #17233b08; }
    div[data-testid="stMetric"] label { color: #64738c; }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #17233b; }
    div.stButton > button { border-radius: 10px; min-height: 2.65rem; font-weight: 600; }
    div[data-testid="stExpander"] { background: #fff; border: 1px solid #e5eaf2; border-radius: 12px; }
    div[data-testid="stAlert"] { border-radius: 12px; }
    [data-testid="stCaptionContainer"] { color: #5c6b84; }
    @media (max-width: 720px) {
        .main .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 1.3rem; }
        .rm-header h1 { font-size: 1.65rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def active_settings() -> Settings:
    if "researchmate_settings" not in st.session_state:
        st.session_state.researchmate_settings = get_settings()
    return st.session_state.researchmate_settings


def paper_service() -> PaperService:
    return PaperService(active_settings())


def selected_paper_ids(records: list[PaperRecord], key: str, *, minimum: int = 0) -> list[str]:
    eligible = [paper for paper in records if paper.status == PaperStatus.PROCESSED]
    labels = {
        f"{paper.paper_title} · {paper.document_id[:8]}": paper.document_id
        for paper in eligible
    }
    selection = st.multiselect(
        "Select papers",
        options=list(labels),
        key=key,
        placeholder="Choose one or more processed papers",
        help="Only selected papers are used in retrieval and analysis.",
    )
    if minimum and len(selection) < minimum:
        st.caption(f"Select at least {minimum} papers to continue.")
    return [labels[label] for label in selection]


def page_header(title: str, subtitle: str, *, eyebrow: str = "ResearchMate workspace") -> None:
    st.markdown(
        f"<header class='rm-header'><div class='rm-eyebrow'>{escape(eyebrow)}</div>"
        f"<h1>{escape(title)}</h1><p>{escape(subtitle)}</p></header>",
        unsafe_allow_html=True,
    )


def navigate_to(page: str) -> None:
    """Switch the sidebar navigation from a dashboard shortcut."""
    st.session_state.main_navigation = page


def invoke_workflow(
    *,
    query: str,
    task_type: str,
    document_ids: list[str],
    thread_id: str,
) -> dict[str, Any]:
    configure_langsmith(active_settings())
    state = {
        "user_query": query,
        "task_type": task_type,
        "selected_document_ids": document_ids,
    }
    with GraphRuntime(active_settings()) as runtime:
        return runtime.invoke(state, thread_id=thread_id)


def display_citations(citations: list[dict[str, Any]]) -> None:
    if not citations:
        return
    with st.expander(f"Supporting passages ({len(citations)})", expanded=False):
        for citation in citations:
            title = citation.get("paper_title", "Unknown paper")
            page = citation.get("page_number", "?")
            chunk = citation.get("chunk_id", "?")
            st.markdown(f"**[{citation.get('citation_id', '?')}] {title} · page {page}**")
            st.caption(f"Document `{citation.get('document_id', '')}` · chunk `{chunk}`")
            st.write(citation.get("quote", ""))
            st.divider()


def display_result(result: dict[str, Any], *, key: str) -> None:
    status = result.get("task_status", "unknown")
    if status == "completed":
        st.success(result.get("generated_response") or "Analysis completed.")
    elif status == "insufficient_evidence":
        st.info(result.get("generated_response") or "The selected papers did not provide enough evidence.")
    else:
        st.error(result.get("generated_response") or "The workflow could not complete.")
    for error in result.get("errors", []):
        st.caption(error)
    display_citations(result.get("citations", []))


def show_dashboard(records: list[PaperRecord]) -> None:
    page_header("Research dashboard", "Your papers and research activity at a glance.", eyebrow="Overview")
    total_chunks = sum(paper.indexed_chunk_count for paper in records)
    processed = sum(paper.status == PaperStatus.PROCESSED for paper in records)
    needing_attention = sum(paper.status != PaperStatus.PROCESSED for paper in records)
    metric_cols = st.columns(4)
    metric_cols[0].metric("Papers", len(records))
    metric_cols[1].metric("Ready to query", processed)
    metric_cols[2].metric("Indexed chunks", total_chunks)
    metric_cols[3].metric("Needs attention", needing_attention)

    st.markdown("#### Continue your research")
    action_cols = st.columns(3)
    with action_cols[0]:
        st.button(
            "Ask your papers",
            type="primary",
            width="stretch",
            key="dashboard_chat",
            on_click=navigate_to,
            args=("Research chat",),
        )
    with action_cols[1]:
        st.button(
            "Upload a paper",
            width="stretch",
            key="dashboard_upload",
            on_click=navigate_to,
            args=("Upload papers",),
        )
    with action_cols[2]:
        st.button(
            "Compare papers",
            width="stretch",
            key="dashboard_compare",
            on_click=navigate_to,
            args=("Compare papers",),
        )

    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("Recent papers")
        if records:
            rows = [
                {
                    "Paper": paper.paper_title,
                    "Status": paper.status.value,
                    "Pages": paper.page_count,
                    "Indexed chunks": paper.indexed_chunk_count,
                }
                for paper in records[:8]
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.info("Upload a research paper to start building your library.")
    with right:
        st.subheader("Processing status")
        if records:
            for paper in records[:8]:
                if paper.status == PaperStatus.PROCESSED and paper.indexed_chunk_count:
                    st.success(f"{paper.paper_title} · indexed")
                elif paper.status == PaperStatus.PROCESSED:
                    st.warning(f"{paper.paper_title} · ready, not indexed")
                elif paper.status == PaperStatus.NEEDS_OCR:
                    st.warning(f"{paper.paper_title} · scanned PDF; OCR required")
                else:
                    st.error(f"{paper.paper_title} · {paper.status.value}")
        else:
            st.caption("Processing updates will appear here.")


def show_uploads(service: PaperService, records: list[PaperRecord]) -> None:
    page_header(
        "Upload and manage papers",
        "Add PDFs to your library, check processing, and manage their indexes.",
        eyebrow="Your library",
    )
    files = st.file_uploader(
        "Choose research PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        help="Multiple papers can be uploaded together. Duplicate file contents are detected automatically.",
    )
    if files and st.button("Process selected PDFs", type="primary", key="process_uploads"):
        progress = st.progress(0, text="Preparing uploads…")
        for index, uploaded in enumerate(files, start=1):
            with st.status(f"Processing {uploaded.name}", expanded=True) as status_box:
                try:
                    outcome = service.ingest_pdf(uploaded.name, uploaded.getvalue())
                    if outcome.duplicate:
                        st.info(outcome.message)
                    elif outcome.record.status == PaperStatus.PROCESSED:
                        st.write(outcome.message)
                        try:
                            indexer = IndexingService(active_settings(), service.repository)
                            try:
                                indexing = indexer.index_paper(outcome.record, outcome.pages)
                            finally:
                                indexer.close()
                            st.success(f"Indexed {indexing.chunk_count} chunks.")
                        except Exception as exc:
                            logger.exception("Upload indexing failed (%s)", type(exc).__name__)
                            st.warning(
                                "The PDF was extracted, but indexing failed. Check the OpenAI key and retry indexing from document management."
                            )
                    else:
                        st.warning(outcome.message)
                    status_box.update(label=f"Finished {uploaded.name}", state="complete")
                except Exception as exc:
                    logger.exception("Upload processing failed (%s)", type(exc).__name__)
                    st.error("This PDF could not be processed. Check that it is a valid PDF and try again.")
                    status_box.update(label=f"Failed {uploaded.name}", state="error")
            progress.progress(index / len(files), text=f"Processed {index} of {len(files)} files")
        st.rerun()

    st.subheader("Document library")
    if not records:
        st.info("No documents have been uploaded yet.")
        return
    for paper in records:
        with st.container(border=True):
            details, actions = st.columns([4, 1.5])
            with details:
                st.markdown(f"### {paper.paper_title}")
                st.caption(
                    f"{paper.original_filename} · {paper.page_count} pages · "
                    f"{paper.status.value} · {paper.indexed_chunk_count} indexed chunks"
                )
                if paper.status == PaperStatus.NEEDS_OCR:
                    st.warning("This looks like a scanned PDF. It needs OCR before its text can be searched.")
                elif paper.error:
                    st.error(paper.error)
            with actions:
                if paper.status == PaperStatus.PROCESSED and st.button(
                    "Index / re-index", key=f"index_{paper.document_id}", width="stretch"
                ):
                    try:
                        pages = service.load_pages(paper.document_id)
                        indexer = IndexingService(active_settings(), service.repository)
                        try:
                            result = indexer.index_paper(paper, pages)
                        finally:
                            indexer.close()
                        st.success(f"Indexed {result.chunk_count} chunks.")
                        st.rerun()
                    except Exception as exc:
                        logger.exception("Paper indexing failed (%s)", type(exc).__name__)
                        st.error("Indexing failed. Check model configuration and try again.")
                if st.button(
                    "Remove paper", key=f"remove_{paper.document_id}", width="stretch"
                ):
                    try:
                        service.remove_paper(paper.document_id)
                        st.toast("Paper and indexed chunks removed.")
                        st.rerun()
                    except Exception as exc:
                        logger.exception("Paper removal failed (%s)", type(exc).__name__)
                        st.error("The paper could not be removed from local storage.")


def show_chat(records: list[PaperRecord]) -> None:
    page_header(
        "Research chat",
        "Ask a question and review the paper passages behind each answer.",
        eyebrow="Ask",
    )
    ready = [paper for paper in records if paper.status == PaperStatus.PROCESSED]
    if not ready:
        st.info("Upload and process at least one paper before starting a research chat.")
        return
    selected = selected_paper_ids(ready, "chat_selected_papers")
    if not selected:
        st.info("Choose at least one paper above to enable the question box.")
    thread_id = st.session_state.setdefault("chat_thread_id", uuid.uuid4().hex)
    messages = st.session_state.setdefault("chat_messages", [])
    for index, message in enumerate(messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("citations"):
                display_citations(message["citations"])
    question = st.chat_input("Ask a question about your selected papers…", disabled=not selected)
    if question:
        st.session_state.chat_messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving evidence and preparing a grounded answer…"):
                try:
                    result = invoke_workflow(
                        query=question,
                        task_type="qa",
                        document_ids=selected,
                        thread_id=thread_id,
                    )
                except Exception as exc:
                    logger.exception("Chat workflow failed (%s)", type(exc).__name__)
                    result = {
                        "task_status": "failed",
                        "generated_response": "The research workflow could not run. Check local storage and model configuration.",
                        "citations": [],
                        "errors": [],
                    }
            display_result(result, key=f"chat_{len(messages)}")
        st.session_state.chat_messages.append(
            {
                "role": "assistant",
                "content": result.get("generated_response") or "The workflow could not complete.",
                "citations": result.get("citations", []),
            }
        )


def show_summary(records: list[PaperRecord]) -> None:
    page_header(
        "Paper summary",
        "Build a structured overview with citations to the original pages.",
        eyebrow="Summarize",
    )
    choices = [paper for paper in records if paper.status == PaperStatus.PROCESSED]
    if not choices:
        st.info("Upload and process a paper before generating a summary.")
        return
    labels = {f"{paper.paper_title} · {paper.document_id[:8]}": paper.document_id for paper in choices}
    label = st.selectbox("Paper to summarize", list(labels), key="summary_paper")
    if st.button("Generate structured summary", type="primary", key="run_summary"):
        with st.spinner("Reading paper sections and building the summary…"):
            try:
                result = invoke_workflow(
                    query="Create a structured research summary of the selected paper.",
                    task_type="summary",
                    document_ids=[labels[label]],
                    thread_id=st.session_state.setdefault("summary_thread_id", uuid.uuid4().hex),
                )
                st.session_state.summary_result = result
            except Exception as exc:
                logger.exception("Summary workflow failed (%s)", type(exc).__name__)
                st.session_state.summary_result = {
                    "task_status": "failed",
                    "errors": ["The summary workflow could not run. Check model configuration."],
                }
    if "summary_result" in st.session_state:
        display_result(st.session_state.summary_result, key="summary_result")


def show_comparison(records: list[PaperRecord]) -> None:
    page_header(
        "Paper comparison",
        "Compare what each paper reports, with sources shown for every supported value.",
        eyebrow="Compare",
    )
    selected = selected_paper_ids(records, "comparison_selected_papers", minimum=2)
    if st.button("Compare selected papers", type="primary", disabled=len(selected) < 2):
        with st.spinner("Extracting and comparing selected-paper evidence…"):
            try:
                result = invoke_workflow(
                    query="Compare the objectives, methods, data, conditions, metrics, findings, results, and limitations.",
                    task_type="comparison",
                    document_ids=selected,
                    thread_id=st.session_state.setdefault("comparison_thread_id", uuid.uuid4().hex),
                )
                st.session_state.comparison_result = result
            except Exception as exc:
                logger.exception("Comparison workflow failed (%s)", type(exc).__name__)
                st.session_state.comparison_result = {
                    "task_status": "failed",
                    "errors": ["The comparison workflow could not run. Check model configuration."],
                }
    if "comparison_result" in st.session_state:
        result = st.session_state.comparison_result
        display_result(result, key="comparison_result")
        dimensions = (result.get("structured_output") or {}).get("dimensions", [])
        titles = (result.get("structured_output") or {}).get("paper_titles", {})
        if dimensions:
            paper_ids = list(titles)
            rows = []
            for dimension in dimensions:
                values = {
                    entry["document_id"]: entry["value"]
                    for entry in dimension.get("entries", [])
                }
                row = {"Dimension": dimension["label"]}
                row.update(
                    {
                        titles.get(paper_id, paper_id[:8]): values.get(paper_id, "Not reported")
                        for paper_id in paper_ids
                    }
                )
                rows.append(row)
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def show_disagreement(records: list[PaperRecord]) -> None:
    page_header(
        "Disagreement analysis",
        "Check whether findings conflict, reflect different study designs, or complement each other.",
        eyebrow="Analyze claims",
    )
    selected = selected_paper_ids(records, "disagreement_selected_papers", minimum=2)
    if st.button("Analyze selected papers", type="primary", disabled=len(selected) < 2):
        with st.spinner("Extracting claims and checking their evidence…"):
            try:
                result = invoke_workflow(
                    query="Identify whether findings in these papers disagree and explain any supported causes.",
                    task_type="disagreement",
                    document_ids=selected,
                    thread_id=st.session_state.setdefault("disagreement_thread_id", uuid.uuid4().hex),
                )
                st.session_state.disagreement_result = result
            except Exception as exc:
                logger.exception("Disagreement workflow failed (%s)", type(exc).__name__)
                st.session_state.disagreement_result = {
                    "task_status": "failed",
                    "errors": ["The disagreement workflow could not run. Check model configuration."],
                }
    if "disagreement_result" in st.session_state:
        result = st.session_state.disagreement_result
        display_result(result, key="disagreement_result")
        findings = (result.get("structured_output") or {}).get("findings", [])
        if findings:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Relationship": finding["relationship_label"],
                            "Topic": finding["topic"],
                            "Claims": "\n".join(
                                f"{claim['paper_title']}: {claim['claim']}"
                                for claim in finding["claims"]
                            ),
                            "Explanation": finding["explanation"],
                        }
                        for finding in findings
                    ]
                ),
                hide_index=True,
                width="stretch",
            )


def show_settings() -> None:
    page_header(
        "Settings",
        "Choose the models and retrieval options for this session.",
        eyebrow="Configuration",
    )
    current = active_settings()
    with st.form("researchmate_settings_form"):
        st.markdown("#### Models")
        provider = st.selectbox(
            "Model provider",
            options=("openai", "ollama"),
            index=("openai", "ollama").index(current.model_provider),
            format_func=lambda value: "OpenAI API (paid usage)" if value == "openai" else "Ollama (local)",
            help="Ollama runs models on the machine hosting this app and does not use an API key.",
        )
        api_key = current.openai_api_key
        if provider == "openai":
            model_cols = st.columns(2)
            model = model_cols[0].text_input("OpenAI chat model", value=current.openai_model)
            embedding_model = model_cols[1].text_input(
                "OpenAI embedding model", value=current.openai_embedding_model
            )
            api_key = st.text_input(
                "Replace OpenAI API key (optional)",
                type="password",
                value="",
                help="Leave empty to keep the key already loaded from .env or this session.",
            ) or current.openai_api_key
            ollama_chat_model = current.ollama_chat_model
            ollama_embedding_model = current.ollama_embedding_model
            ollama_base_url = current.ollama_base_url
        else:
            ollama_cols = st.columns(2)
            ollama_chat_model = ollama_cols[0].text_input(
                "Ollama chat model", value=current.ollama_chat_model
            )
            ollama_embedding_model = ollama_cols[1].text_input(
                "Ollama embedding model", value=current.ollama_embedding_model
            )
            ollama_base_url = st.text_input(
                "Ollama server URL",
                value=current.ollama_base_url,
                help="For a local app, keep http://localhost:11434. A cloud app needs a separately reachable Ollama server.",
            )
            model = current.openai_model
            embedding_model = current.openai_embedding_model
            st.caption("Download the selected models first with `ollama pull`. No OpenAI API key is used in Ollama mode.")
        st.divider()
        st.markdown("#### Chunking and retrieval")
        chunk_cols = st.columns(3)
        chunk_size = chunk_cols[0].number_input(
            "Chunk size", min_value=100, max_value=20000, value=current.chunk_size, step=100
        )
        chunk_overlap = chunk_cols[1].number_input(
            "Chunk overlap",
            min_value=0,
            max_value=max(0, int(chunk_size) - 1),
            value=min(current.chunk_overlap, max(0, int(chunk_size) - 1)),
            step=10,
        )
        top_k = chunk_cols[2].number_input(
            "Retrieval top-k", min_value=1, max_value=50, value=current.retrieval_top_k
        )
        st.divider()
        st.markdown("#### LangSmith tracing")
        tracing = st.checkbox(
            "Enable optional tracing",
            value=current.langsmith_tracing,
            help="Tracing sends graph/model inputs, which can include retrieved paper passages, to LangSmith.",
        )
        tracing_cols = st.columns(2)
        langsmith_key = tracing_cols[0].text_input(
            "Replace LangSmith API key (optional)", type="password", value=""
        )
        langsmith_project = tracing_cols[1].text_input(
            "LangSmith project", value=current.langsmith_project
        )
        submitted = st.form_submit_button("Apply settings", type="primary")
    if submitted:
        try:
            effective = replace(
                current,
                openai_model=model.strip(),
                openai_embedding_model=embedding_model.strip(),
                openai_api_key=api_key,
                model_provider=provider,
                ollama_base_url=ollama_base_url.strip(),
                ollama_chat_model=ollama_chat_model.strip(),
                ollama_embedding_model=ollama_embedding_model.strip(),
                chunk_size=int(chunk_size),
                chunk_overlap=int(chunk_overlap),
                retrieval_top_k=int(top_k),
                langsmith_tracing=tracing,
                langsmith_api_key=langsmith_key.strip() or current.langsmith_api_key,
                langsmith_project=langsmith_project.strip(),
            )
            st.session_state.researchmate_settings = effective
            st.success("Settings applied for this session.")
            if effective.embedding_identity != current.embedding_identity:
                st.warning(
                    "The embedding model changed. Re-index every paper from Upload papers before searching; existing vectors use a different embedding space."
                )
        except (ConfigurationError, ValueError) as exc:
            st.error(str(exc))
    st.info(
        "Changing chunk settings affects future indexing and paper workflows. Existing vectors are not re-indexed automatically."
    )


def main() -> None:
    st.sidebar.markdown(
        "<div class='rm-brand'><h2>📚 ResearchMate</h2><span>AI research workspace</span></div>",
        unsafe_allow_html=True,
    )
    page = st.sidebar.radio(
        "Workspace",
        [
            "Dashboard",
            "Upload papers",
            "Research chat",
            "Summarize paper",
            "Compare papers",
            "Disagreement analysis",
            "Settings",
        ],
        key="main_navigation",
        label_visibility="collapsed",
    )
    try:
        service = paper_service()
        records = service.list_papers()
    except Exception as exc:
        logger.exception("Could not load local paper library (%s)", type(exc).__name__)
        st.error("The local paper library could not be loaded. Inspect the paper registry and restart the app.")
        records = []
        service = paper_service()

    if page == "Dashboard":
        show_dashboard(records)
    elif page == "Upload papers":
        show_uploads(service, records)
    elif page == "Research chat":
        show_chat(records)
    elif page == "Summarize paper":
        show_summary(records)
    elif page == "Compare papers":
        show_comparison(records)
    elif page == "Disagreement analysis":
        show_disagreement(records)
    else:
        show_settings()


if __name__ == "__main__":
    main()
