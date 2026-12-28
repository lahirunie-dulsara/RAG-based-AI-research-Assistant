# ResearchMate AI

ResearchMate AI is a local Streamlit workspace for asking grounded questions about scientific papers. It extracts text from uploaded PDFs, indexes page-level chunks in Chroma, and routes each task to a focused LangGraph workflow. Answers and analyses show citations that the application builds from real paper, page, and chunk metadata.

The project implements all 13 planned phases. The regular test suite uses local fixtures and mocked model outputs. Live OpenAI and Ragas scoring are opt-in because they use external APIs and may incur charges.

## What you can do

- Upload several PDFs, detect duplicate files, and see extraction and indexing status.
- Remove a paper and its indexed chunks, or retry indexing after a configuration issue.
- Ask a question across selected papers and inspect the passages used to answer it.
- Create an evidence-linked summary of one paper.
- Compare two or more papers across objectives, methods, architectures, datasets, conditions, metrics, findings, results, and limitations.
- Analyze whether claims conflict, differ because of study design, complement each other, or cannot be compared from available evidence.
- Evaluate retrieval with Precision@K and Recall@K; optionally run Ragas context precision, context recall, faithfulness, and answer relevancy.
- Enable LangSmith tracing when you want to inspect model and graph runs.

## Start the app

### 1. Create and activate a virtual environment

Use Python 3.11 or newer. From PowerShell in the project root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Choose a model provider

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

For hosted OpenAI models, set `MODEL_PROVIDER=openai` and add `OPENAI_API_KEY`.

For local, no-API-billing inference, install [Ollama](https://ollama.com/download), open PowerShell, and download the default models:

```powershell
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

Then set `MODEL_PROVIDER=ollama` in `.env` (or choose **Ollama (local)** on the Settings page). Keep `OLLAMA_BASE_URL=http://localhost:11434` when the app and Ollama run on the same computer. The application uses Ollama for both chat and embeddings, so no OpenAI key is needed. Models download to your computer and inference uses its memory and CPU/GPU.

### 3. Launch Streamlit

With the virtual environment activated:

```powershell
streamlit run app.py
```

Or without activating it:

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Streamlit prints a local URL, usually `http://localhost:8501`. Open that URL in your browser.

## First use

1. Open **Upload papers**, choose one or more PDF papers, and click **Process selected PDFs**.
2. Text-based PDFs are extracted and indexed. The selected provider creates embeddings (locally with Ollama or through OpenAI). A scanned or image-only PDF is marked as needing OCR; OCR is not currently built in.
3. Open **Research chat**, select one or more processed papers, and ask a question. Expand **Supporting passages** to see the source text and exact page/chunk citation.
4. Use **Summarize paper** for one selected paper.
5. Use **Compare papers** or **Disagreement analysis** with at least two selected papers.
6. Check the Dashboard for document and indexed-chunk counts. Use **Index / re-index** from the document library if initial indexing failed.

## Architecture

```mermaid
flowchart TD
    UI[Streamlit app.py] --> Papers[PaperService]
    Papers --> Loader[LangChain PyMuPDF4LLMLoader]
    Loader --> Splitter[RecursiveCharacterTextSplitter]
    Splitter --> Index[IndexingService]
    Index --> Embed[OpenAI or local Ollama embeddings]
    Embed --> Chroma[(Persistent Chroma)]
    UI --> Main[Main LangGraph]
    Main --> Router{Task routing}
    Router --> QA[QA subgraph]
    Router --> Summary[Summary map-reduce]
    Router --> Compare[Comparison map-reduce]
    Router --> Disagree[Disagreement analysis]
    QA --> Retriever[LangChain retriever]
    Retriever --> Chroma
    QA --> Chat[OpenAI or local Ollama chat model]
    Summary --> Chat
    Compare --> Chat
    Disagree --> Chat
    Main --> Validate[Evidence validation and response finalization]
    Validate --> UI
    Main --> Checkpoint[(SQLite thread checkpoints)]
```

The UI calls application services and graph workflows rather than containing PDF, retrieval, or prompt logic itself. LangChain handles document objects, splitting, embeddings, vector-store access, prompts, and model integrations. LangGraph controls which workflow runs and passes a typed state between explicit nodes.

### Project layout

- `app.py` — Streamlit pages and UI-to-service integration.
- `researchmate/config.py` — validated environment settings.
- `researchmate/ingestion/` — PDF extraction, paper registry, chunking, and Chroma indexing.
- `researchmate/retrieval/` — Chroma store and LangChain retriever.
- `researchmate/graphs/` — typed state, main router, and QA, summary, comparison, disagreement subgraphs.
- `researchmate/prompts/` and `researchmate/schemas/` — prompt templates and Pydantic model outputs.
- `researchmate/services/` — OpenAI model factories and citation construction.
- `researchmate/evaluation/` — dataset parsing, retrieval metrics, Ragas scoring, and CLI runner.
- `tests/` — unit tests plus opt-in OpenAI integration tests.
- `data/uploads/`, `data/chroma_db/`, and `data/checkpoints.sqlite` — local runtime data. These are ignored by Git.

## Configuration

| Variable | Purpose | Default |
| --- | --- | --- |
| `MODEL_PROVIDER` | Select `openai` or `ollama` | `openai` |
| `OPENAI_API_KEY` | OpenAI access for chat and embeddings | required only for OpenAI |
| `OPENAI_MODEL` | Chat model used by research workflows | `gpt-4.1-mini` |
| `OPENAI_EMBEDDING_MODEL` | Embedding model used by Chroma indexing and queries | `text-embedding-3-small` |
| `OLLAMA_BASE_URL` | Ollama server reachable by the app | `http://localhost:11434` |
| `OLLAMA_CHAT_MODEL` | Local chat model; pull it with Ollama first | `qwen2.5:3b` |
| `OLLAMA_EMBEDDING_MODEL` | Local embedding model; pull it with Ollama first | `nomic-embed-text` |
| `CHUNK_SIZE` | Characters in each page-bounded text chunk | `1200` |
| `CHUNK_OVERLAP` | Character overlap between chunks on the same page | `180` |
| `RETRIEVAL_TOP_K` | Number of chunks returned for QA | `5` |
| `UPLOADS_DIR` | Local PDF storage | `data/uploads` |
| `CHROMA_DIR` | Persistent Chroma data | `data/chroma_db` |
| `CHECKPOINT_DB` | SQLite LangGraph checkpoints | `data/checkpoints.sqlite` |
| `PAPER_REGISTRY_PATH` | Local paper metadata registry | `data/papers.json` |
| `LANGSMITH_TRACING` | Enable LangSmith tracing | `false` |
| `LANGSMITH_API_KEY` | LangSmith credential when tracing is enabled | empty |
| `LANGSMITH_PROJECT` | LangSmith project name | `researchmate-ai` |

The Settings page overrides provider, model, chunk, retrieval, and tracing options for the current Streamlit session. It does not write secrets into `.env`. Changing the embedding provider/model or chunk configuration requires using **Index / re-index** for each paper. Chroma collections are separated by embedding model so incompatible vector dimensions are not mixed.

## How the research workflows work

### Ingestion and indexing

When you upload a PDF, `PaperService` hashes its bytes to detect duplicates and gives a new paper a generated document ID. The LangChain `PyMuPDF4LLMLoader` extracts page documents. Each page keeps the paper ID, title, and page number. Empty/corrupted files are reported, and image-only scans are flagged for OCR.

`IndexingService` applies LangChain's `RecursiveCharacterTextSplitter` to each page independently, so a chunk does not cross unrelated page boundaries. Stable chunk IDs include source identity, chunk configuration, and embedding provider/model. The service checks a fingerprint before embedding, skips unchanged papers, and writes vectors and scalar metadata to persistent Chroma. Removing a paper deletes its vectors as well as its PDF and registry entry.

### Question answering (RAG)

1. The graph receives the question and selected document IDs.
2. A LangChain retriever queries Chroma with the selected-paper filter and configured top-k.
3. The QA prompt receives only those retrieved chunks plus recent conversation context.
4. The chat model returns a Pydantic `AnswerDraft` containing claims and evidence IDs.
5. Python checks each evidence ID and builds citations from retrieved document metadata. A model cannot invent paper titles, pages, or chunk IDs to create a citation.
6. Unsupported claims are omitted. If no supported claims remain, the response says evidence was insufficient.

The main graph stores conversation state in SQLite checkpoints keyed by a thread ID. Streamlit gives each chat session its own ID.

### Summarization

The summary workflow requires one selected paper. It reloads the extracted pages, splits them with the configured LangChain splitter, maps each chunk to short observations, then reduces those observations into the objective, problem, methodology, dataset, setup, metrics, findings, limitations, and conclusion. Each returned field must reference mapped evidence IDs. The app resolves those IDs to real citations; unsupported fields are omitted.

### Comparison

The comparison workflow requires at least two unique paper IDs. It maps chunks from only the selected papers, then asks for paper-specific structured entries across nine comparison dimensions. Missing/unsupported cells are labeled “Not reported in the available extracted evidence.” Numerical results are not ranked or treated as directly comparable unless the evidence supports compatible conditions, datasets, and metrics.

### Disagreement analysis

The disagreement workflow extracts claims from chunks of each selected paper, then classifies claim relationships as direct contradiction, different datasets, experimental conditions, methodologies, or metrics, complementary findings, or insufficient evidence. A direct contradiction requires comparable evidence, not just different numbers. A finding is returned only when it has supported claims from at least two selected papers and valid source references.

## Evaluation

Create a JSONL file with one case per line. Source IDs are the 32-character document IDs shown in the app's document library (the UI currently shows a shortened ID; the full ID is available in citation details or `data/papers.json`). Relevant passages should be copied from the paper and verified by a person.

```json
{"question":"What outcome was measured?","expected_answer":"A human-verified answer from the paper.","expected_source_documents":["<full-document-id>"],"expected_relevant_passages":["An exact relevant passage from the paper."],"candidate_document_ids":["<full-document-id>"]}
```

Run the real QA graph and deterministic retrieval metrics:

```powershell
python -m researchmate.evaluation.run_evaluation --dataset path\to\cases.jsonl
```

Add Ragas LLM-judged context precision, context recall, faithfulness, and answer relevancy with `--ragas`. This makes additional OpenAI chat and embedding API calls:

```powershell
python -m researchmate.evaluation.run_evaluation --dataset path\to\cases.jsonl --ragas --output reports\ragas-results.json
```

The runner writes a detailed JSON file and a sibling CSV. `Precision@K` measures the share of the first K chunks whose paper IDs are in the expected source set. `Recall@K` measures how many expected source papers appear in those results. Passage-level precision/recall are also computed when expected passages are provided. Ragas metrics use its current metric collection APIs; the older top-level `ragas.evaluate` API is not used. See the [Ragas RAG evaluation guide](https://docs.ragas.io/en/stable/getstarted/rag_eval/) and [metric overview](https://docs.ragas.io/en/stable/concepts/metrics/overview/).

## Tests

Run the offline suite from the project root:

```powershell
python -m unittest discover -s tests -v
```

It covers settings, PDF extraction, metadata, duplicates, chunking/indexing, retrieval and filters, citations, graph routing and persistence, QA/summary/comparison/disagreement workflows, evaluation metrics, and Streamlit page rendering. The Ragas metric construction test uses local objects only; it does not score data or call OpenAI.

Live OpenAI integration checks are in `tests/test_integration_openai.py`. They are skipped unless **both** a key is configured and the opt-in flag is set. To run them in PowerShell:

```powershell
$env:RESEARCHMATE_RUN_INTEGRATION = "true"
python -m unittest tests.test_integration_openai -v
Remove-Item Env:RESEARCHMATE_RUN_INTEGRATION
```

These checks make real chat and embedding calls and run the structured QA graph; they may incur API charges. Keep the flag unset for ordinary test runs. No API key is printed by the tests.

Local Ollama integration checks are in `tests/test_integration_ollama.py`. After installing and starting Ollama and pulling the configured models, run:

```powershell
$env:RESEARCHMATE_RUN_OLLAMA_INTEGRATION = "true"
python -m unittest tests.test_integration_ollama -v
Remove-Item Env:RESEARCHMATE_RUN_OLLAMA_INTEGRATION
```

These make real local chat and embedding calls but do not use an OpenAI key or hosted model API. They are skipped by the standard suite.

## Manual functionality check

After launching the app and selecting a provider:

1. Upload one selectable-text PDF. Expect an extracted/processed status and an indexed chunk count. Upload the same file again; expect duplicate detection and no second paper entry.
2. Ask Research chat a question answered directly in that paper. Expect an answer and a supporting passage with the paper title and page. Ask something absent from the paper; expect an insufficient-evidence response.
3. Generate a summary for the paper. Expect only fields supported by the text, with source citations.
4. Upload a second paper and run Compare papers. Expect per-paper table entries and “Not reported” labels for absent details. Check that differing result numbers are not automatically called better or worse.
5. Run Disagreement analysis. Expect cited claims from both papers and a relationship category, or an insufficient-evidence result if no relationship is established.
6. Change retrieval top-k in Settings and ask another question. The selected setting is session-scoped. Remove one test paper from the document library and confirm its record and indexed chunks disappear.
7. For the evaluation CLI, create a curated JSONL case using the exact document ID and passage, then run the evaluation command. Check the JSON detail and CSV summary under `reports/`. Add `--ragas` only when you want extra judge-model requests.

For an Ollama functionality check, make sure the Ollama desktop app/service is running and both models have been pulled. Select **Ollama (local)** in Settings, apply it, re-index your uploaded paper(s), then run the chat, summary, comparison, or disagreement workflow. You can also test the model endpoint from PowerShell with `ollama run qwen2.5:3b "Say ready"`.

## Redeploy on Streamlit Community Cloud

The `app.py` file remains the entry point. To publish UI changes from your local clone:

1. Run the tests locally and check `git status`.
2. Commit the intended app/theme/docs changes and push them to the same GitHub branch that Community Cloud deploys:

   ```powershell
   git add app.py .streamlit/config.toml tests/test_app.py README.md
   git commit -m "Polish ResearchMate interface"
   git push origin <deployment-branch>
   ```

3. Community Cloud watches the connected GitHub repository and updates after a pushed commit. Code/theme updates normally appear quickly; dependency changes can take longer while packages install. If the old version remains, open **Manage app** and check Cloud logs. Use **Reboot app** to force a fresh build when needed.
4. Keep credentials out of Git. For OpenAI, add `MODEL_PROVIDER`, `OPENAI_API_KEY`, `OPENAI_MODEL`, and `OPENAI_EMBEDDING_MODEL` as Community Cloud secrets. A Streamlit Community Cloud app cannot reach `http://localhost:11434` on your personal computer. Ollama mode works when Streamlit and Ollama run on the same machine; for a cloud deployment you would need a separately hosted, network-reachable Ollama server and configure `OLLAMA_BASE_URL` to it. That server may have hosting costs.

The screenshot's **Manage app** control is the Community Cloud app menu. See Streamlit's official [app management guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app), [deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), and [secrets guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management) for current controls and secret entry.

## LangSmith tracing and privacy

Tracing is disabled by default. Enable it in the Settings page or set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env`. LangChain and LangGraph traces can include prompts, retrieved paper passages, model responses, graph inputs/outputs, and execution details. Only enable tracing for documents you are permitted to send to your LangSmith project. API keys are not logged by this app.

## Known limitations

- Scanned PDFs are flagged but not OCR-processed; extraction quality depends on selectable text.
- Ollama mode avoids per-request API billing but requires local disk space and enough system memory; performance depends on your CPU/GPU. It does not provide local inference to a separately hosted Streamlit Community Cloud app.
- Summary, comparison, and disagreement map each selected paper chunk. Long papers or many selected papers can use many model calls and cost more than QA retrieval.
- Local SQLite checkpoints and filesystem Chroma are designed for a single-machine portfolio app, not a multi-user hosted service. A hosted deployment should use managed storage/checkpointing and authentication.
- Ragas scores are model-based estimates and can vary. They supplement, not replace, human review of research claims and citations.
- The default integration `langchain-pymupdf4llm` has licensing terms that should be reviewed before redistribution or commercial use.

## Future improvements

- Add OCR for image-only PDFs and clearer page-level extraction quality indicators.
- Add hybrid lexical/semantic retrieval and reranking.
- Add authentication, per-user storage isolation, and managed Postgres/Chroma infrastructure for hosted use.
- Add broader benchmark datasets, reproducible evaluation runs, and human review workflows.
- Add export of cited summaries and comparisons to Markdown or PDF.
