# Test guide

## Offline tests

From the project root, run:

```powershell
python -m unittest discover -s tests -v
```

These tests use temporary files, deterministic local embeddings, fake paper services, and injected model drafts. They do not require an OpenAI key or call OpenAI. The Ragas test constructs metric objects and validates dataset mapping but does not score examples.

## Live OpenAI integration tests

`test_integration_openai.py` is deliberately gated. It runs only when `OPENAI_API_KEY` is configured and `RESEARCHMATE_RUN_INTEGRATION` is set to `true`, `1`, or `yes`.

```powershell
$env:RESEARCHMATE_RUN_INTEGRATION = "true"
python -m unittest tests.test_integration_openai -v
Remove-Item Env:RESEARCHMATE_RUN_INTEGRATION
```

The tests call the configured chat model, embedding model, and structured QA graph. They can incur API charges. The normal test-discovery command leaves them skipped unless the explicit flag is present.

## Evaluation runner

RAG evaluation uses a curated JSON/JSONL dataset and the real QA graph. It requires an OpenAI key and indexed papers referenced by the dataset. Ragas scoring is separately enabled with `--ragas`, because it makes additional LLM and embedding requests. See the root README's Evaluation section for the record format and commands.
