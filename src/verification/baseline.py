"""Phase 14 Task 2: reuse and validate the completed zero-shot baseline."""

from __future__ import annotations

import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

SOURCE_RESULTS = (
    OUTPUTS_DIR / "phase11_task4_gemini_scoped_full_results.json"
)
BENCHMARK_SCHEMA = OUTPUTS_DIR / "benchmark_schema.json"
BENCHMARK_SPLITS = OUTPUTS_DIR / "benchmark_splits.json"

OUTPUT_JSON = OUTPUTS_DIR / "phase14_task2_zero_shot_baseline.json"
OUTPUT_CSV = OUTPUTS_DIR / "phase14_task2_zero_shot_baseline.csv"

EXPECTED_QUESTION_COUNT = 924
CONDITION_NAME = "zero_shot"


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file not found: {path}")

    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def load_frozen_test_questions() -> dict[str, dict[str, str]]:
    """Load all valid questions belonging to held-out test documents."""

    schema = load_json(BENCHMARK_SCHEMA)
    splits = load_json(BENCHMARK_SPLITS)

    assignments = splits.get("document_assignments")
    if not isinstance(assignments, list):
        raise ValueError(
            "benchmark_splits.json has no valid document_assignments list."
        )

    test_document_ids = {
        row.get("document_id")
        for row in assignments
        if isinstance(row, dict)
        and row.get("split") == "test"
        and isinstance(row.get("document_id"), str)
    }
    if not test_document_ids:
        raise ValueError("No held-out test documents found.")

    questions = schema.get("questions")
    if not isinstance(questions, list):
        raise ValueError("benchmark_schema.json has no questions list.")

    frozen: dict[str, dict[str, str]] = {}
    for row in questions:
        if not isinstance(row, dict):
            continue

        question_id = row.get("question_id")
        document_id = row.get("document_id")
        question_text = row.get("question_text")

        if document_id not in test_document_ids:
            continue
        if not all(
            isinstance(value, str) and value.strip()
            for value in (question_id, document_id, question_text)
        ):
            continue
        if question_id in frozen:
            raise ValueError(f"Duplicate frozen question ID: {question_id}")

        frozen[question_id] = {
            "document_id": document_id,
            "question_text": question_text,
        }

    if not frozen:
        raise ValueError("No valid questions found in the held-out test split.")

    return frozen


def require_nonnegative_number(
    value: Any,
    field_name: str,
    question_id: str,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{field_name} is missing or invalid for {question_id}."
        )
    if value < 0:
        raise ValueError(f"{field_name} is negative for {question_id}.")
    return float(value)

def print_answer_preview(
    rows: list[dict[str, Any]],
    limit: int = 4,
) -> None:
    """Print a small sample of the saved questions and zero-shot answers."""

    if limit < 1:
        raise ValueError("Preview limit must be at least 1.")

    print(f"\nSAMPLE QUESTIONS AND ZERO-SHOT ANSWERS ({min(limit, len(rows))})")
    for index, row in enumerate(rows[:limit], start=1):
        print(f"\n--- Example {index} ---")
        print(f"Question: {row['question_text']}")
        print(f"Answer: {row['answer']}")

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
        actual = source.get(key)
        if actual != expected:
            raise ValueError(
                f"Source run metadata mismatch for {key}: "
                f"expected {expected!r}, found {actual!r}."
            )

    source_ids = source.get("benchmark_question_ids")
    if (
        not isinstance(source_ids, list)
        or len(source_ids) != EXPECTED_QUESTION_COUNT
        or not all(isinstance(question_id, str) for question_id in source_ids)
        or len(set(source_ids)) != EXPECTED_QUESTION_COUNT
    ):
        raise ValueError(
            "Source run must contain 924 unique string benchmark question IDs."
        )

    unknown_ids = [
        question_id
        for question_id in source_ids
        if question_id not in frozen_questions
    ]
    if unknown_ids:
        raise ValueError(
            "Source benchmark IDs include questions outside the frozen "
            f"test split; first unknown ID: {unknown_ids[0]}"
        )

    expected_ids = source_ids

    source_results = source.get("results")
    if not isinstance(source_results, list):
        raise ValueError("Source run has no results list.")
    if len(source_results) != EXPECTED_QUESTION_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_QUESTION_COUNT} result rows; "
            f"found {len(source_results)}."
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
            raise ValueError(f"Unknown source question ID: {question_id!r}")
        if question_id in seen_ids:
            raise ValueError(f"Duplicate source result: {question_id}")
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
            raise ValueError(f"Missing zero-shot condition for {question_id}.")
        if condition.get("condition") != CONDITION_NAME:
            raise ValueError(f"Incorrect condition label for {question_id}.")
        if condition.get("status") != "success":
            raise ValueError(
                f"Zero-shot result is not successful for {question_id}: "
                f"{condition.get('status')!r}."
            )

        answer = condition.get("raw_content")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Empty zero-shot answer for {question_id}.")

        prompt_tokens = condition.get("prompt_tokens")
        completion_tokens = condition.get("completion_tokens")
        latency = require_nonnegative_number(
            condition.get("latency_seconds"),
            "latency_seconds",
            question_id,
        )
        attempts = condition.get("attempts")

        if not isinstance(prompt_tokens, int) or prompt_tokens < 0:
            raise ValueError(f"Invalid prompt token count for {question_id}.")
        if not isinstance(completion_tokens, int) or completion_tokens < 0:
            raise ValueError(
                f"Invalid completion token count for {question_id}."
            )
        if not isinstance(attempts, int) or attempts < 1:
            raise ValueError(f"Invalid attempt count for {question_id}.")

        rows.append(
            {
                "question_number": result.get("question_number"),
                "question_id": question_id,
                "document_id": frozen["document_id"],
                "question_text": frozen["question_text"],
                "status": condition["status"],
                "answer": answer,
                "finish_reason": condition.get("finish_reason"),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "latency_seconds": latency,
                "attempts": attempts,
            }
        )

    if seen_ids != set(expected_ids):
        missing = len(set(expected_ids) - seen_ids)
        raise ValueError(f"Source results are missing {missing} questions.")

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
        "schema_version": "phase14-task2-zero-shot-v1",
        "phase": 14,
        "task": 2,
        "task_name": "Direct LLM generation zero-shot baseline",
        "status": "complete",
        "generation_condition": CONDITION_NAME,
        "generation_context": "No retrieved evidence supplied",
        "benchmark": {
            "question_count": EXPECTED_QUESTION_COUNT,
            "split": "frozen held-out test split",
            "question_ids_validated_against_frozen_split": True,
        },
        "source_run": {
            "path": str(SOURCE_RESULTS),
            "phase": source["phase"],
            "task": source["task"],
            "retrieval_scope_metadata": source["retrieval_scope"],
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
        "finish_reason",
        "prompt_tokens",
        "completion_tokens",
        "latency_seconds",
        "attempts",
    ]
    with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(rows)

    print("ZERO-SHOT BASELINE")
    print(f"Source: {SOURCE_RESULTS}")
    print(f"Provider/model: {source['provider']} / {source['model']}")
    print("Generation context: no retrieved evidence")
    print(f"Held-out questions available: {len(frozen_questions)}")
    print(f"Benchmark questions evaluated: {summary['questions_evaluated']}")
    print(f"Successful answers: {summary['successful_answers']}")
    print(f"Failed answers: {summary['failed_answers']}")
    print(f"Mean latency: {summary['mean_latency_seconds']:.4f} seconds")
    print(f"Median latency: {summary['median_latency_seconds']:.4f} seconds")
    print(f"Prompt tokens: {summary['total_prompt_tokens']}")
    print(f"Completion tokens: {summary['total_completion_tokens']}")
    print_answer_preview(rows, limit=4)
    print(f"JSON output: {OUTPUT_JSON}")
    print(f"CSV output: {OUTPUT_CSV}")
    print("PHASE 14 TASK 2: PASS")


if __name__ == "__main__":
    main()