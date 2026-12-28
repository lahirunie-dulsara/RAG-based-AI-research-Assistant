"""Streamlit interface for ResearchMate AI."""

from __future__ import annotations

import logging
import uuid
from dataclasses import replace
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
    .stApp { background: #f5f7fb; }
    [data-testid="stSidebar"] { background: #101b32; }
    [data-testid="stSidebar"] * { color: #eff4ff; }
    .rm-brand { padding: .4rem 0 1rem; }
    .rm-brand h1 { color: #182846; font-size: 2.2rem; margin-bottom: .15rem; }
    .rm-brand p { color: #62728d; margin-top: 0; }
    div[data-testid="stMetric"] { background: white; border: 1px solid #e5eaf2; padding: 1rem; border-radius: 12px; }
    div.stButton > button { border-radius: 9px; }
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
        help="Only selected papers are used in retrieval and analysis.",
    )
    if minimum and len(selection) < minimum:
        st.caption(f"Select at least {minimum} papers to continue.")
    return [labels[label] for label in selection]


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
    st.title("Research dashboard")
    st.caption("Your local library and research workspace at a glance.")
    total_chunks = sum(paper.indexed_chunk_count for paper in records)
    processed = sum(paper.status == PaperStatus.PROCESSED for paper in records)
    needing_attention = sum(paper.status != PaperStatus.PROCESSED for paper in records)
    metric_cols = st.columns(4)
    metric_cols[0].metric("Papers", len(records))
    metric_cols[1].metric("Ready to query", processed)
    metric_cols[2].metric("Indexed chunks", total_chunks)
    metric_cols[3].metric("Needs attention", needing_attention)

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
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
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
    st.title("Upload and manage papers")
    st.caption("Add selectable-text research PDFs. Uploaded files stay in local application storage.")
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
                    st.warning("This appears to be a scanned PDF. OCR is not enabled yet.")
                elif paper.error:
                    st.error(paper.error)
            with actions:
                if paper.status == PaperStatus.PROCESSED and st.button(
                    "Index / re-index", key=f"index_{paper.document_id}", use_container_width=True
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
                    "Remove paper", key=f"remove_{paper.document_id}", use_container_width=True
                ):
                    try:
                        service.remove_paper(paper.document_id)
                        st.toast("Paper and indexed chunks removed.")
                        st.rerun()
                    except Exception as exc:
                        logger.exception("Paper removal failed (%s)", type(exc).__name__)
                        st.error("The paper could not be removed from local storage.")


def show_chat(records: list[PaperRecord]) -> None:
    st.title("Research chat")
    st.caption("Ask evidence-grounded questions across selected papers. Each response shows its source passages.")
    ready = [paper for paper in records if paper.status == PaperStatus.PROCESSED]
    if not ready:
        st.info("Upload and process at least one paper before starting a research chat.")
        return
    selected = selected_paper_ids(ready, "chat_selected_papers")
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
    st.title("Paper summarization")
    st.caption("Generate a structured, page-cited summary of one selected paper.")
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
    st.title("Paper comparison")
    st.caption("Compare methods and findings paper by paper, with source citations.")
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
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def show_disagreement(records: list[PaperRecord]) -> None:
    st.title("Disagreement analysis")
    st.caption("Check whether papers conflict, differ because of study design, or provide complementary findings.")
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
                use_container_width=True,
            )


def show_settings() -> None:
    st.title("Settings")
    st.caption("These controls apply to this Streamlit session. Secrets are never shown after entry.")
    current = active_settings()
    with st.form("researchmate_settings_form"):
        st.subheader("Models")
        model = st.text_input("OpenAI chat model", value=current.openai_model)
        embedding_model = st.text_input(
            "OpenAI embedding model", value=current.openai_embedding_model
        )
        api_key = st.text_input("Replace OpenAI API key (optional)", type="password", value="")
        st.subheader("Chunking and retrieval")
        chunk_size = st.number_input(
            "Chunk size", min_value=100, max_value=20000, value=current.chunk_size, step=100
        )
        chunk_overlap = st.number_input(
            "Chunk overlap", min_value=0, max_value=max(0, int(chunk_size) - 1),
            value=min(current.chunk_overlap, max(0, int(chunk_size) - 1)), step=10,
        )
        top_k = st.number_input(
            "Retrieval top-k", min_value=1, max_value=50, value=current.retrieval_top_k
        )
        st.subheader("Optional LangSmith tracing")
        tracing = st.checkbox(
            "Enable LangSmith tracing",
            value=current.langsmith_tracing,
            help="Tracing sends graph/model inputs, which can include retrieved paper passages, to LangSmith.",
        )
        langsmith_key = st.text_input("Replace LangSmith API key (optional)", type="password", value="")
        langsmith_project = st.text_input("LangSmith project", value=current.langsmith_project)
        submitted = st.form_submit_button("Apply settings", type="primary")
    if submitted:
        try:
            effective = replace(
                current,
                openai_model=model.strip(),
                openai_embedding_model=embedding_model.strip(),
                openai_api_key=api_key.strip() or current.openai_api_key,
                chunk_size=int(chunk_size),
                chunk_overlap=int(chunk_overlap),
                retrieval_top_k=int(top_k),
                langsmith_tracing=tracing,
                langsmith_api_key=langsmith_key.strip() or current.langsmith_api_key,
                langsmith_project=langsmith_project.strip(),
            )
            st.session_state.researchmate_settings = effective
            st.success("Settings applied for this session.")
            st.rerun()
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
