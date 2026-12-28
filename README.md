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

Phases 1 through 12 are implemented and verified with local tests. Research workflow and Ragas API paths are tested without live model calls; no OpenAI evaluation requests have been made.


## Phase 2: configuration and model integrations

The dependency manifest and `.env.example` define the install-time and runtime configuration. Copy `.env.example` to `.env`, set `OPENAI_API_KEY`, and optionally enable LangSmith tracing. Install into a Python 3.11+ virtual environment with:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The current LangChain documentation marks `PyMuPDFLoader` from `langchain-community` as legacy because that package is sunset. This project uses the maintained LangChain `PyMuPDF4LLMLoader` integration (`langchain-pymupdf4llm`) in the ingestion phase. Review that dependency's AGPL/commercial licensing terms before distributing the application.

`researchmate.config.Settings` validates model names, tracing credentials, chunk parameters, and local storage paths. `researchmate.services.llm_service` centralizes the `ChatOpenAI` and `OpenAIEmbeddings` factories. Constructing either client does not make an API request; invocation does.

Run configuration tests with `python -m unittest tests.test_config`.


Phase 2 is implemented: the current dependency ranges were resolved and installed successfully with Python 3.12, configuration and OpenAI client construction were verified without API calls, and the settings tests pass. No live OpenAI or LangSmith request has been made.


## Phase 3: PDF ingestion and paper management

PDF uploads are extracted one page at a time with LangChain's `PyMuPDF4LLMLoader`. Page metadata is normalized to one-based page numbers and carries the paper ID, title, original filename, and page ID. Upload bytes are SHA-256 hashed for duplicate detection and saved under generated IDs. A small atomic JSON registry stores paper metadata and processing status without storing extracted page text.

The ingestion service reports processed, empty, failed, and OCR-required papers. Image-only PDFs are flagged for OCR; OCR itself is not enabled. A paper can be removed from the registry and local upload storage. Indexed-chunk deletion will be connected when Chroma indexing is implemented in Phase 4.

Run ingestion and configuration tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_config tests.test_ingestion -v
```




## Phase 4: chunking and Chroma indexing

Each extracted page is split independently with LangChain `RecursiveCharacterTextSplitter`, using `CHUNK_SIZE` and `CHUNK_OVERLAP`. Chunk metadata retains paper ID, title, page number, and source page ID. Stable chunk IDs and an index fingerprint allow the indexer to skip unchanged papers before embedding. Chroma is accessed through `langchain-chroma` and persists under `CHROMA_DIR`.

Paper removal deletes matching Chroma IDs before deleting the local PDF and registry record. Unit tests use deterministic local embeddings; no OpenAI API call is made by the indexing tests.

Run the implemented phase tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_config tests.test_ingestion tests.test_indexing -v
```




## Phase 5: semantic retrieval

`RetrieverService` creates a LangChain `BaseRetriever` around the persistent Chroma vector store. Retrieval accepts an optional list of paper IDs and configurable top-k. An empty paper selection returns no results. Returned LangChain Documents retain original paper/page/chunk metadata and include the Chroma distance for evidence inspection. The retrieval service and vector-store boundary can be extended with hybrid retrieval or reranking later.

Run the local retrieval tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_retrieval -v
```




## Phase 6: LangGraph state and orchestration

The main graph uses a typed `ResearchState`, a deterministic task selector, conditional routing to dedicated QA, summary, comparison, and disagreement subgraphs, evidence validation, and response finalization. The evidence node only retains citations whose document ID, page, and chunk match source documents, and blocks a response without a matching citation.

`GraphRuntime` uses LangGraph `SqliteSaver` with a required `thread_id`, so checkpointed conversation histories remain isolated and survive local process restarts. Strict msgpack decoding is enabled for checkpoint data. SQLite is intended for this local portfolio deployment; a multi-process hosted deployment should use a managed checkpointer such as Postgres.

Run graph tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_graphs -v
```



## Phase 7: grounded research question answering

The main graph now routes QA requests into a dedicated LangGraph subgraph. It retrieves only from the selected paper IDs, passes the retrieved passages and a bounded conversation history to a LangChain prompt, and requests a Pydantic `AnswerDraft` through the chat model's structured-output integration. Claims without valid evidence IDs are omitted. Citation labels and their paper title, document ID, page, chunk, and quoted passage are constructed in Python from the actual retrieved Documents, so the model cannot invent citation metadata. If retrieval finds no passages or no claim can be tied to retrieved evidence, the graph returns an explicit insufficient-evidence response. Retrieval and generation errors return safe status messages and are logged without logging passage contents.

The QA workflow is implemented as a LangGraph `StateGraph` subgraph with conditional routing around retrieval. Comparison and disagreement requests also route to dedicated subgraphs. SQLite checkpoints and thread IDs continue to provide isolated conversation state. These API choices follow the current LangChain chat model structured output and LangGraph persistence documentation: [chat model integrations](https://docs.langchain.com/oss/python/integrations/chat) and [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence).

Run the implemented workflow tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_qa_graph tests.test_graphs -v
```

Run all implemented phase tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_config tests.test_ingestion tests.test_indexing tests.test_retrieval tests.test_graphs tests.test_qa_graph -v
```

## Phase 8: structured paper summarization

The main graph routes summary requests to a dedicated LangGraph workflow. It requires exactly one selected paper, reloads its extracted pages from the local PDF store, and applies the existing page-bounded LangChain `RecursiveCharacterTextSplitter`. Each chunk is mapped to a short list of observations, then a structured reduction produces the research objective, problem, methodology, dataset, experimental setup, metrics, findings, limitations, and conclusion. Fields without supported evidence remain absent. The reduce step must associate each returned field with map evidence IDs; application code validates those IDs and creates citations from actual chunk metadata. Invalid or unsupported fields are omitted.

The map-reduce flow avoids passing the complete paper to one prompt. Mapping is performed per configured chunk and reduction sees only the intermediate observations with their evidence IDs. Model calls remain injectable for tests; no live OpenAI request has been made. Run summary workflow tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_summary_graph tests.test_graphs -v
```

Run all implemented phase tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_config tests.test_ingestion tests.test_indexing tests.test_retrieval tests.test_graphs tests.test_qa_graph tests.test_summary_graph -v
```

## Phase 9: cross-paper comparison

The main graph routes comparison requests to a dedicated LangGraph workflow. It requires at least two unique selected paper IDs, loads and chunks only those papers, maps each chunk into concise comparison observations, and reduces the observations into structured per-paper entries for objectives, methods, architectures, datasets, experimental conditions, metrics, findings, results, and limitations. Every reported value must cite valid evidence IDs. Missing or invalidly supported entries are displayed as “Not reported in the available extracted evidence”; they are not converted into negative findings.

Numerical results remain paper-specific. The comparison prompt forbids judging values as better or worse unless the evidence establishes compatible experimental conditions, datasets, and metrics. Evidence-backed comparability notes are separately cited. Run comparison workflow tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_comparison_graph tests.test_graphs -v
```

Run all implemented phase tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_config tests.test_ingestion tests.test_indexing tests.test_retrieval tests.test_graphs tests.test_qa_graph tests.test_summary_graph tests.test_comparison_graph -v
```

## Phase 10: disagreement analysis

The main graph routes disagreement requests to a dedicated workflow. It loads and chunks only the selected papers, extracts paper-specific claims and topics from each chunk, then compares the claims in a structured reduction step. Relationships are classified as direct contradiction, different datasets, experimental conditions, methodologies, or metrics, complementary findings, or insufficient evidence. A direct contradiction requires evidence that the claims concern comparable conditions; differing numerical values alone do not qualify.

Every accepted finding must include claims from at least two selected papers. Claim evidence IDs are checked against the source document for each claim, and the explanation and claims are rendered with citations created from original paper, page, and chunk metadata. Invalid or unsupported relationships are omitted. If the available evidence cannot establish a relationship, the workflow returns an explicit insufficient-evidence result. Run disagreement workflow tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_disagreement_graph tests.test_graphs -v
```

Run all implemented phase tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_config tests.test_ingestion tests.test_indexing tests.test_retrieval tests.test_graphs tests.test_qa_graph tests.test_summary_graph tests.test_comparison_graph tests.test_disagreement_graph -v
```

## Phase 11: Streamlit interface

The root `app.py` provides a dashboard, multi-PDF upload and document management, research chat, structured summary, cross-paper comparison, disagreement analysis, and settings pages. Upload processing displays progress, duplicate detection, extraction status, and indexing status. The document library supports retrying or refreshing indexing and removing papers with their Chroma chunks. Chat sessions use per-session thread IDs; responses show expandable source passages with paper, page, and chunk information. Comparison and disagreement pages render structured tables alongside cited findings.

The settings page applies model, chunking, retrieval, and optional LangSmith tracing changes to the current Streamlit session. Secret inputs are password fields and are not displayed after entry. Changing chunk configuration does not automatically re-index existing vectors; users can explicitly run index/re-index from document management. OCR remains unavailable for scanned PDFs.

Start the application from the project root with:

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Run the complete current local test suite, including Streamlit page smoke tests, with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Phase 12: RAG evaluation and optional LangSmith tracing

`researchmate.evaluation.dataset` loads curated JSON arrays or JSONL records. Each case includes `question`, `expected_answer`, `expected_source_documents` (uploaded paper IDs), `expected_relevant_passages`, and optional `candidate_document_ids` to scope retrieval. The evaluator invokes the actual QA graph and saves its answer, retrieved source metadata, retrieval metrics, and errors. Precision@K and Recall@K are computed against the expected source document IDs; passage precision and recall are also reported when exact relevant passages are supplied.

Ragas scoring is opt-in because it performs additional model and embedding calls. The evaluator uses Ragas 0.4 metric collections directly for context precision, context recall, faithfulness, and answer relevancy. It avoids the deprecated top-level `ragas.evaluate` API. For current Ragas usage, see [Ragas RAG evaluation](https://docs.ragas.io/en/stable/getstarted/rag_eval/) and [metric overview](https://docs.ragas.io/en/stable/concepts/metrics/overview/).

Create a JSONL file with one object per line, for example:

```json
{"question":"What outcome was measured?","expected_answer":"A human-verified answer from the paper.","expected_source_documents":["<uploaded-document-id>"],"expected_relevant_passages":["An exact relevant passage from the paper."],"candidate_document_ids":["<uploaded-document-id>"]}
```

Replace the placeholders with an uploaded paper ID and manually verified answer and passage. Run evaluation from the project root:

```powershell
.\.venv\Scripts\python.exe -m researchmate.evaluation.run_evaluation --dataset path\to\cases.jsonl
```

To add Ragas scores, pass `--ragas`; this makes additional LLM and embedding API calls:

```powershell
.\.venv\Scripts\python.exe -m researchmate.evaluation.run_evaluation --dataset path\to\cases.jsonl --ragas --output reports\ragas-results.json
```

The runner writes JSON details and a sibling CSV summary. Reports under `reports/` are ignored by Git. LangSmith remains opt-in through the Settings page or `.env`; enabling tracing sends graph and model inputs, including retrieved passages, to the configured LangSmith project. Evaluation and Ragas unit tests use no live API calls.
