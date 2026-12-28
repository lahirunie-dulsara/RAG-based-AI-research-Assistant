"""Command-line runner for local ResearchMate RAG evaluations."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

import pandas as pd

from researchmate.config import get_settings
from researchmate.evaluation.dataset import load_evaluation_dataset
from researchmate.evaluation.evaluator import run_pipeline_evaluation, score_with_ragas


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate ResearchMate retrieval and grounded QA.")
    parser.add_argument("--dataset", required=True, help="Curated JSON or JSONL evaluation dataset.")
    parser.add_argument(
        "--output",
        default="reports/rag_evaluation.json",
        help="Output JSON path. A sibling CSV summary is also written.",
    )
    parser.add_argument("--top-k", type=int, help="Override RETRIEVAL_TOP_K for this run.")
    parser.add_argument(
        "--ragas",
        action="store_true",
        help="Run Ragas LLM-judged metrics. This makes additional model and embedding API calls.",
    )
    return parser


def run_cli(argv: list[str] | None = None) -> Path:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    examples = load_evaluation_dataset(args.dataset)
    top_k = args.top_k if args.top_k is not None else get_settings().retrieval_top_k
    results = run_pipeline_evaluation(examples, top_k=top_k)
    if args.ragas:
        scores = score_with_ragas(results)
        for row, score in zip(results, scores):
            row["ragas_metrics"] = score

    metric_names = set().union(*(row["retrieval_metrics"].keys() for row in results))
    if args.ragas:
        metric_names.update(
            set().union(*(row.get("ragas_metrics", {}).keys() for row in results))
        )
    means: dict[str, float | None] = {}
    for metric_name in sorted(metric_names):
        values = [
            row["retrieval_metrics"].get(metric_name)
            if metric_name in row["retrieval_metrics"]
            else row.get("ragas_metrics", {}).get(metric_name)
            for row in results
        ]
        numeric = [float(value) for value in values if value is not None]
        means[metric_name] = mean(numeric) if numeric else None

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(Path(args.dataset)),
        "top_k": top_k,
        "ragas_enabled": args.ragas,
        "mean_metrics": means,
        "results": results,
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    rows_for_csv = [
        {
            "question": row["question"],
            "task_status": row["task_status"],
            **row["retrieval_metrics"],
            **row.get("ragas_metrics", {}),
            "response": row["response"],
            "errors": " | ".join(row["errors"]),
        }
        for row in results
    ]
    csv_path = output.with_suffix(".csv")
    pd.DataFrame(rows_for_csv).to_csv(csv_path, index=False)
    print(f"Wrote {output}")
    print(f"Wrote {csv_path}")
    print(json.dumps(means, indent=2))
    return output


if __name__ == "__main__":
    run_cli()
