# ResearchMate AI

ResearchMate AI is a portfolio application for grounded research-paper exploration. It is planned around local PDF ingestion, LangChain retrieval, and explicit LangGraph workflows for question answering, structured summaries, cross-paper comparisons, and disagreement analysis.

## Proposed architecture

```text
Streamlit UI (app.py)
  -> application services (paper lifecycle, citations, model configuration)
  -> LangGraph workflow router and typed state
       -> QA | Summary | Comparison | Disagreement workflows
  -> LangChain loaders, splitters, embeddings, retrievers, and Chroma vector store
  -> local persistent paper registry and vector data
```

Ingestion will preserve paper ID, title, source page, and chunk ID. Retrieval will be scoped to selected papers. Citations will be resolved by application code from retrieved metadata. Structured workflows will return typed results and evidence references. Evaluation and LangSmith tracing will remain optional integrations.

## Planned project layout

- `app.py` — Streamlit entry point and UI composition.
- `researchmate/config.py` — environment-backed settings.
- `researchmate/ingestion/` — PDF loading, chunking, indexing, and paper lifecycle.
- `researchmate/retrieval/` — embeddings, Chroma access, retrievers, and evidence conversion.
- `researchmate/graphs/` — shared state, routing, nodes, and task workflows.
- `researchmate/services/` — application services and citation construction.
- `researchmate/prompts/` and `researchmate/schemas/` — prompts and validated structured outputs.
- `researchmate/evaluation/` — evaluation dataset, metrics, and Ragas integration.
- `tests/` — unit tests and credential-gated integration tests.
- `data/uploads/` and `data/chroma_db/` — local runtime data, excluded from version control.

## Delivery phases

1. Project structure and architecture (current phase).
2. Dependency, environment, and model configuration.
3. PDF ingestion and paper management.
4. LangChain chunking and Chroma indexing.
5. Semantic retrieval and paper filtering.
6. LangGraph state, routing, and task workflows.
7. Grounded research question answering.
8. Structured summarization.
9. Cross-paper comparison.
10. Disagreement analysis.
11. Streamlit interface integration.
12. Ragas evaluation and optional LangSmith tracing.
13. Automated tests and complete operating documentation.

## Current status

This repository is initialized with the application package layout. Runtime behavior will be documented as each phase is implemented and verified.
