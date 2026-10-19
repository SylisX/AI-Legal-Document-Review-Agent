"""Phase 14 Task 4: reuse and preview the scoped BM25 baseline."""

from __future__ import annotations

import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Reuse the held-out split loader from the Task 2 script.
from src.verification.baseline import load_frozen_test_questions


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

SOURCE_RESULTS = (
    OUTPUTS_DIR / "phase11_task4_gemini_scoped_full_results.json"
)
OUTPUT_JSON = OUTPUTS_DIR / "phase14_task4_bm25_baseline.json"
OUTPUT_CSV = OUTPUTS_DIR / "phase14_task4_bm25_baseline.csv"

EXPECTED_QUESTION_COUNT = 924
CONDITION_NAME = "vanilla_rag"


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")

    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def print_answer_preview(
    rows: list[dict[str, Any]],
    limit: int = 4,
) -> None:
    """Print structured BM25 RAG answers in a readable Q&A format."""

    if limit < 1:
        raise ValueError("Preview limit must be at least 1.")

    print(f"\nSAMPLE BM25 RAG QUESTIONS AND ANSWERS ({min(limit, len(rows))})")

    for index, row in enumerate(rows[:limit], start=1):
        print(f"\n--- Example {index} ---")
        print(f"Question: {row['question_text']}")

        raw_answer = row["answer"]
        try:
            parsed = json.loads(raw_answer)
        except (json.JSONDecodeError, TypeError):
            print(f"Answer: {raw_answer}")
            continue

        summary = parsed.get("review_summary")
        if isinstance(summary, str) and summary.strip():
            print(f"Answer: {summary}")
        else:
            print("Answer:")

        claims = parsed.get("atomic_claims", [])
        if isinstance(claims, list) and claims:
            print("Claims:")
            for claim_number, claim in enumerate(claims, start=1):
                if not isinstance(claim, dict):
                    continue

                text = claim.get("claim")
                if isinstance(text, str) and text.strip():
                    print(f"  {claim_number}. {text}")

                    evidence_ids = claim.get("cited_evidence_ids", [])
                    if isinstance(evidence_ids, list) and evidence_ids:
                        print(f"     Evidence: {', '.join(map(str, evidence_ids))}")


def main() -> None:
    frozen_questions = load_frozen_test_questions()
    source = load_json(SOURCE_RESULTS)

    required_metadata = {
        "phase": 11,
        "task": 4,
        "mode": "full",
        "status": "complete",
        "retrieval_scope": "scoped",
        "provider": "gemini",
        "model": "gemini-3.1-flash-lite",
        "question_count": EXPECTED_QUESTION_COUNT,
        "completed_questions": EXPECTED_QUESTION_COUNT,
        "failed_calls": 0,
    }
    for key, expected in required_metadata.items():
        if source.get(key) != expected:
            raise ValueError(
                f"Source metadata mismatch for {key}: "
                f"expected {expected!r}, found {source.get(key)!r}."
            )

    source_ids = source.get("benchmark_question_ids")
    if (
        not isinstance(source_ids, list)
        or len(source_ids) != EXPECTED_QUESTION_COUNT
        or not all(isinstance(question_id, str) for question_id in source_ids)
        or len(set(source_ids)) != EXPECTED_QUESTION_COUNT
    ):
        raise ValueError(
            "Source run must contain 924 unique benchmark question IDs."
        )

    unknown_ids = [
        question_id
        for question_id in source_ids
        if question_id not in frozen_questions
    ]
    if unknown_ids:
        raise ValueError(
            "Source run contains a question outside the held-out test split: "
            f"{unknown_ids[0]}"
        )

    source_results = source.get("results")
    if (
        not isinstance(source_results, list)
        or len(source_results) != EXPECTED_QUESTION_COUNT
    ):
        raise ValueError(
            f"Expected {EXPECTED_QUESTION_COUNT} source result rows."
        )

    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for result in source_results:
        if not isinstance(result, dict):
            raise ValueError("A source result row is not an object.")

        question_id = result.get("question_id")
        if (
            not isinstance(question_id, str)
            or question_id not in frozen_questions
        ):
            raise ValueError(f"Unknown question ID: {question_id!r}")
        if question_id in seen_ids:
            raise ValueError(f"Duplicate result for {question_id}.")
        seen_ids.add(question_id)

        frozen = frozen_questions[question_id]
        if result.get("document_id") != frozen["document_id"]:
            raise ValueError(f"Document ID mismatch for {question_id}.")
        if result.get("question_text") != frozen["question_text"]:
            raise ValueError(f"Question text mismatch for {question_id}.")

        conditions = result.get("conditions")
        condition = (
            conditions.get(CONDITION_NAME)
            if isinstance(conditions, dict)
            else None
        )
        if not isinstance(condition, dict):
            raise ValueError(f"Missing vanilla_rag result for {question_id}.")
        if condition.get("condition") != CONDITION_NAME:
            raise ValueError(f"Incorrect condition label for {question_id}.")
        if condition.get("status") != "success":
            raise ValueError(
                f"BM25 answer is not successful for {question_id}."
            )

        answer = condition.get("raw_content")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Empty BM25 answer for {question_id}.")

        validation = condition.get("structured_validation")
        if not isinstance(validation, dict) or validation.get("valid") is not True:
            raise ValueError(
                f"Structured answer validation failed for {question_id}."
            )

        prompt_tokens = condition.get("prompt_tokens")
        completion_tokens = condition.get("completion_tokens")
        latency = condition.get("latency_seconds")
        attempts = condition.get("attempts")

        if not isinstance(prompt_tokens, int) or prompt_tokens < 0:
            raise ValueError(f"Invalid prompt token count for {question_id}.")
        if not isinstance(completion_tokens, int) or completion_tokens < 0:
            raise ValueError(
                f"Invalid completion token count for {question_id}."
            )
        if (
            isinstance(latency, bool)
            or not isinstance(latency, (int, float))
            or latency < 0
        ):
            raise ValueError(f"Invalid latency for {question_id}.")
        if not isinstance(attempts, int) or attempts < 1:
            raise ValueError(f"Invalid attempt count for {question_id}.")

        cited_ids = validation.get("cited_evidence_ids", [])
        if not isinstance(cited_ids, list):
            raise ValueError(f"Invalid cited evidence IDs for {question_id}.")

        rows.append(
            {
                "question_number": result.get("question_number"),
                "question_id": question_id,
                "document_id": frozen["document_id"],
                "question_text": frozen["question_text"],
                "status": condition["status"],
                "answer": answer,
                "cited_evidence_ids": cited_ids,
                "finish_reason": condition.get("finish_reason"),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "latency_seconds": float(latency),
                "attempts": attempts,
            }
        )

    if seen_ids != set(source_ids):
        raise ValueError("Source result rows do not match the benchmark IDs.")

    latencies = [row["latency_seconds"] for row in rows]
    summary = {
        "questions_evaluated": len(rows),
        "successful_answers": len(rows),
        "failed_answers": 0,
        "mean_latency_seconds": round(statistics.mean(latencies), 4),
        "median_latency_seconds": round(statistics.median(latencies), 4),
        "total_prompt_tokens": sum(row["prompt_tokens"] for row in rows),
        "total_completion_tokens": sum(
            row["completion_tokens"] for row in rows
        ),
    }

    artifact = {
        "schema_version": "phase14-task4-bm25-baseline-v1",
        "phase": 14,
        "task": 4,
        "task_name": "Vanilla Sparse RAG BM25 baseline",
        "status": "complete",
        "retrieval_method": "BM25",
        "retrieval_scope": "scoped",
        "generation_context": "Retrieved BM25 evidence",
        "benchmark": {
            "question_count": EXPECTED_QUESTION_COUNT,
            "split": "frozen held-out test split",
            "question_ids_validated_against_frozen_split": True,
        },
        "source_run": {
            "path": str(SOURCE_RESULTS),
            "phase": source["phase"],
            "task": source["task"],
            "provider": source["provider"],
            "model": source["model"],
            "temperature": source.get("temperature"),
            "status": source["status"],
        },
        "summary": summary,
        "results": rows,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    with OUTPUT_JSON.open("w", encoding="utf-8") as file:
        json.dump(artifact, file, ensure_ascii=False, indent=2)
        file.write("\n")

    csv_fields = [
        "question_number",
        "question_id",
        "document_id",
        "question_text",
        "status",
        "answer",
        "cited_evidence_ids",
        "finish_reason",
        "prompt_tokens",
        "completion_tokens",
        "latency_seconds",
        "attempts",
    ]
    with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=csv_fields)
        writer.writeheader()

        for row in rows:
            csv_row = dict(row)
            csv_row["cited_evidence_ids"] = json.dumps(
                row["cited_evidence_ids"],
                ensure_ascii=False,
            )
            writer.writerow(csv_row)

    print("BM25 SPARSE RAG BASELINE")
    print(f"Source: {SOURCE_RESULTS}")
    print(f"Provider/model: {source['provider']} / {source['model']}")
    print("Retrieval: scoped BM25")
    print(f"Questions evaluated: {summary['questions_evaluated']}")
    print(f"Successful answers: {summary['successful_answers']}")
    print(f"Failed answers: {summary['failed_answers']}")
    print(f"Mean latency: {summary['mean_latency_seconds']:.4f} seconds")
    print(f"Median latency: {summary['median_latency_seconds']:.4f} seconds")
    print(f"Prompt tokens: {summary['total_prompt_tokens']}")
    print(f"Completion tokens: {summary['total_completion_tokens']}")

    print_answer_preview(rows, limit=4)

    print(f"\nJSON output: {OUTPUT_JSON}")
    print(f"CSV output: {OUTPUT_CSV}")
    print("PHASE 14 TASK 4: PASS")


if __name__ == "__main__":
    main()