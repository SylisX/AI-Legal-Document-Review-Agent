"""Phase 14 Task 3: scoped Dense RAG baseline."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.generation.llm_client import create_llm_client
from src.verification.baseline import load_frozen_test_questions
from src.verification.benchmark import (
    _before_gemini_api_attempt,
    _initialize_gemini_request_budget,
    _is_daily_quota_error,
    run_with_retry,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

RETRIEVAL_RESULTS = (
    OUTPUTS_DIR
    / "phase11_task4_scope_experiment"
    / "per_query_results.json"
)
RETRIEVAL_SUMMARY = (
    OUTPUTS_DIR
    / "phase11_task4_scope_experiment"
    / "summary.json"
)
CORPUS_PATH = OUTPUTS_DIR / "bm25_benchmark_corpus.json"
REFERENCE_RUN = OUTPUTS_DIR / "phase11_task4_gemini_scoped_full_results.json"

OUTPUT_JSON = OUTPUTS_DIR / "phase14_task3_dense_rag_baseline.json"
OUTPUT_CSV = OUTPUTS_DIR / "phase14_task3_dense_rag_baseline.csv"

EXPECTED_QUESTIONS = 924
EVIDENCE_K = 5
SCHEMA_VERSION = "phase14-task3-scoped-dense-rag-v1"


class DailyRequestCapReached(RuntimeError):
    """Raised when this run reaches its user-supplied daily request cap."""


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file not found: {path}")

    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)

def normalize_whitespace(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())

def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")

    temporary_path.replace(path)


def prepare_inputs() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate question alignment and build scoped Dense evidence inputs."""

    frozen_questions = load_frozen_test_questions()
    reference = load_json(REFERENCE_RUN)
    retrieval_rows = load_json(RETRIEVAL_RESULTS)
    corpus_data = load_json(CORPUS_PATH)
    retrieval_summary = load_json(RETRIEVAL_SUMMARY)

    expected_metadata = {
        "mode": "full",
        "status": "complete",
        "retrieval_scope": "scoped",
        "question_count": EXPECTED_QUESTIONS,
        "completed_questions": EXPECTED_QUESTIONS,
    }
    for key, expected in expected_metadata.items():
        if reference.get(key) != expected:
            raise ValueError(
                f"Reference run metadata mismatch for {key}: "
                f"expected {expected!r}, got {reference.get(key)!r}."
            )

    question_ids = reference.get("benchmark_question_ids")
    reference_results = reference.get("results")

    if (
        not isinstance(question_ids, list)
        or len(question_ids) != EXPECTED_QUESTIONS
        or not all(isinstance(qid, str) for qid in question_ids)
        or len(set(question_ids)) != EXPECTED_QUESTIONS
    ):
        raise ValueError("Reference run must contain 924 unique question IDs.")

    if not isinstance(reference_results, list):
        raise ValueError("Reference run has no results list.")
    if len(reference_results) != EXPECTED_QUESTIONS:
        raise ValueError("Reference run does not contain 924 result rows.")

    if not isinstance(retrieval_rows, list):
        raise ValueError("Dense retrieval artifact must be a list.")
    if len(retrieval_rows) != EXPECTED_QUESTIONS:
        raise ValueError(
            f"Expected 924 Dense retrieval rows; found {len(retrieval_rows)}."
        )

    reference_by_id = {
        row.get("question_id"): row
        for row in reference_results
        if isinstance(row, dict)
    }
    retrieval_by_id = {
        row.get("question_id"): row
        for row in retrieval_rows
        if isinstance(row, dict)
    }

    if len(reference_by_id) != EXPECTED_QUESTIONS:
        raise ValueError("Reference run contains duplicate or invalid rows.")
    if len(retrieval_by_id) != EXPECTED_QUESTIONS:
        raise ValueError("Dense retrieval contains duplicate or invalid rows.")

    unknown_ids = [qid for qid in question_ids if qid not in frozen_questions]
    if unknown_ids:
        raise ValueError(
            "Reference run contains a question outside the frozen test split: "
            f"{unknown_ids[0]}"
        )

    corpus_chunks = corpus_data.get("chunks")
    if not isinstance(corpus_chunks, list):
        raise ValueError("BM25 benchmark corpus has no chunks list.")

    chunks_by_id = {
        chunk.get("chunk_id"): chunk
        for chunk in corpus_chunks
        if isinstance(chunk, dict) and isinstance(chunk.get("chunk_id"), str)
    }
    if not chunks_by_id:
        raise ValueError("No valid chunks were loaded from the benchmark corpus.")

    prepared: list[dict[str, Any]] = []

    for question_number, question_id in enumerate(question_ids, start=1):
        reference_row = reference_by_id[question_id]
        retrieval_row = retrieval_by_id.get(question_id)
        if retrieval_row is None:
            raise ValueError(f"Dense results missing for {question_id}.")

        frozen = frozen_questions[question_id]
        if reference_row.get("document_id") != frozen["document_id"]:
            raise ValueError(f"Reference document mismatch for {question_id}.")
        if reference_row.get("question_text") != frozen["question_text"]:
            raise ValueError(f"Reference question text mismatch for {question_id}.")
        if retrieval_row.get("document_id") != frozen["document_id"]:
            raise ValueError(f"Dense retrieval document mismatch for {question_id}.")
        if normalize_whitespace(
            retrieval_row.get("question_text")
        )!= normalize_whitespace(frozen["question_text"]):
            raise ValueError(
            f"Dense retrieval question text mismatch for {question_id}."
            )

        methods = retrieval_row.get("methods")
        scoped_dense = (
            methods.get("scoped_dense")
            if isinstance(methods, dict)
            else None
        )
        candidates = (
            scoped_dense.get("top_50")
            if isinstance(scoped_dense, dict)
            else None
        )
        if not isinstance(candidates, list) or not candidates:
            raise ValueError(f"No scoped Dense results for {question_id}.")

        evidence: list[dict[str, Any]] = []
        retrieved_evidence: list[dict[str, Any]] = []

        for candidate in candidates[:EVIDENCE_K]:
            if candidate.get("document_id") != frozen["document_id"]:
                raise ValueError(
                    f"Cross-contract Dense result found for {question_id}."
                )

            chunk_id = candidate.get("chunk_id")
            chunk = chunks_by_id.get(chunk_id)
            if not isinstance(chunk, dict):
                raise ValueError(
                    f"Dense chunk {chunk_id!r} not found in benchmark corpus."
                )
            if chunk.get("document_id") != frozen["document_id"]:
                raise ValueError(
                    f"Dense chunk {chunk_id!r} belongs to another contract."
                )

            text = chunk.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Dense chunk {chunk_id!r} has no text.")

            evidence.append(
                {
                    "evidence_id": chunk_id,
                    "document_id": frozen["document_id"],
                    "document_title": chunk.get("document_title", ""),
                    "paragraph_index": chunk.get("paragraph_index"),
                    "text": text,
                }
            )
            retrieved_evidence.append(
                {
                    "rank": candidate.get("rank"),
                    "evidence_id": chunk_id,
                    "score": candidate.get("score"),
                    "document_id": frozen["document_id"],
                }
            )

        prepared.append(
            {
                "question_number": question_number,
                "question_id": question_id,
                "document_id": frozen["document_id"],
                "question_text": frozen["question_text"],
                "evidence": evidence,
                "retrieved_evidence": retrieved_evidence,
            }
        )

    metadata = {
        "question_ids": question_ids,
        "provider": reference.get("provider"),
        "model": reference.get("model"),
        "temperature": reference.get("temperature"),
        "retrieval_scope": "scoped",
        "retrieval_method": "Dense semantic retrieval",
        "embedding_model": retrieval_summary.get("corpus", {}).get(
            "embedding_model"
        ),
        "evidence_k": EVIDENCE_K,
        "question_count": len(prepared),
    }
    return metadata, prepared


def load_or_create_checkpoint(
    metadata: dict[str, Any],
) -> dict[str, Any]:
    if OUTPUT_JSON.exists():
        checkpoint = load_json(OUTPUT_JSON)
        if checkpoint.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"Existing output has an incompatible schema: {OUTPUT_JSON}"
            )
        for key in (
            "question_ids",
            "provider",
            "model",
            "retrieval_scope",
            "evidence_k",
        ):
            if checkpoint.get(key) != metadata.get(key):
                raise ValueError(
                    f"Existing checkpoint {key} does not match this run."
                )
        if not isinstance(checkpoint.get("results"), list):
            raise ValueError("Existing checkpoint has no results list.")
        return checkpoint

    return {
        "schema_version": SCHEMA_VERSION,
        "phase": 14,
        "task": 3,
        "task_name": "Vanilla Dense RAG baseline",
        "status": "in_progress",
        **metadata,
        "results": [],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def save_csv(checkpoint: dict[str, Any]) -> None:
    fields = [
        "question_number",
        "question_id",
        "document_id",
        "question_text",
        "status",
        "answer",
        "answer_summary",
        "cited_evidence_ids",
        "structured_output_valid",
        "latency_seconds",
        "prompt_tokens",
        "completion_tokens",
        "attempts",
    ]

    with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for row in checkpoint.get("results", []):
            condition = row.get("dense_rag", {})
            validation = condition.get("structured_validation") or {}
            review = validation.get("review") or {}

            writer.writerow(
                {
                    "question_number": row.get("question_number"),
                    "question_id": row.get("question_id"),
                    "document_id": row.get("document_id"),
                    "question_text": row.get("question_text"),
                    "status": condition.get("status"),
                    "answer": condition.get("raw_content"),
                    "answer_summary": review.get("review_summary"),
                    "cited_evidence_ids": json.dumps(
                        validation.get("cited_evidence_ids", []),
                        ensure_ascii=False,
                    ),
                    "structured_output_valid": validation.get("valid"),
                    "latency_seconds": condition.get("latency_seconds"),
                    "prompt_tokens": condition.get("prompt_tokens"),
                    "completion_tokens": condition.get("completion_tokens"),
                    "attempts": condition.get("attempts"),
                }
            )


def print_preview(checkpoint: dict[str, Any], limit: int = 4) -> None:
    successful = [
        row
        for row in checkpoint.get("results", [])
        if row.get("dense_rag", {}).get("status") == "success"
    ]

    print(f"\nSAMPLE DENSE RAG QUESTIONS AND ANSWERS ({min(limit, len(successful))})")
    for index, row in enumerate(successful[:limit], start=1):
        condition = row["dense_rag"]
        validation = condition.get("structured_validation") or {}
        review = validation.get("review") or {}

        print(f"\n--- Example {index} ---")
        print(f"Question: {row['question_text']}")

        summary = review.get("review_summary")
        if isinstance(summary, str) and summary.strip():
            print(f"Answer: {summary}")
        else:
            print(f"Answer: {condition.get('raw_content', '')}")

        claims = review.get("atomic_claims", [])
        if isinstance(claims, list) and claims:
            print("Claims:")
            for claim_number, claim in enumerate(claims, start=1):
                if isinstance(claim, dict) and claim.get("claim"):
                    print(f"  {claim_number}. {claim['claim']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate scoped Dense inputs without API calls.",
    )
    mode.add_argument(
        "--run",
        action="store_true",
        help="Generate Dense RAG answers; requires confirmed quota.",
    )
    parser.add_argument(
        "--daily-request-cap",
        type=int,
        help="Maximum request attempts this script may make today.",
    )
    parser.add_argument("--max-retries", type=int, default=5)
    args = parser.parse_args()

    metadata, prepared = prepare_inputs()

    print("SCOPED DENSE RAG")
    print(f"Questions prepared: {len(prepared)}")
    print(f"Retrieval method: {metadata['retrieval_method']}")
    print(f"Scope: {metadata['retrieval_scope']}")
    print(f"Embedding model: {metadata['embedding_model']}")
    print(f"Dense evidence per question: up to {metadata['evidence_k']}")

    if args.validate_only:
        print("Scoped Dense input validation: PASS")
        print("Validation-only mode; no API calls were made.")
        return

    if args.daily_request_cap is None or args.daily_request_cap <= 0:
        raise ValueError(
            "For --run, provide --daily-request-cap based on your "
            "currently available provider quota."
        )

    client = create_llm_client()
    if client.provider != metadata["provider"] or client.model != metadata["model"]:
        raise ValueError(
            "Active provider/model must match the saved Phase 11 benchmark "
            f"({metadata['provider']} / {metadata['model']}); found "
            f"{client.provider} / {client.model}."
        )

    checkpoint = load_or_create_checkpoint(metadata)
    checkpoint["daily_request_cap_for_this_run"] = args.daily_request_cap
    existing_by_id = {
        row.get("question_id"): row
        for row in checkpoint.get("results", [])
        if isinstance(row, dict)
    }

    def before_request() -> None:
        _initialize_gemini_request_budget(checkpoint)
        attempts_today = checkpoint.get("gemini_daily_request_attempts", 0)
        if attempts_today >= args.daily_request_cap:
            raise DailyRequestCapReached(
                "Task 3 reached the user-supplied daily request cap "
                f"({attempts_today}/{args.daily_request_cap})."
            )
        _before_gemini_api_attempt(checkpoint, OUTPUT_JSON)

    for item in prepared:
        previous = existing_by_id.get(item["question_id"])
        if (
            isinstance(previous, dict)
            and previous.get("dense_rag", {}).get("status") == "success"
        ):
            continue

        print(
            f"[{item['question_number']:04d}/{len(prepared)}] "
            f"{item['question_id']}"
        )

        try:
            response = run_with_retry(
                client=client,
                condition_name="vanilla_rag",
                question=item["question_text"],
                evidence=item["evidence"],
                max_retries=args.max_retries,
                before_request=before_request,
            )
            response["condition"] = "dense_rag"
            result_row = {
                "question_number": item["question_number"],
                "question_id": item["question_id"],
                "document_id": item["document_id"],
                "question_text": item["question_text"],
                "retrieved_evidence": item["retrieved_evidence"],
                "dense_rag": {
                    "status": "success",
                    **response,
                },
            }
            print(
                "  SUCCESS "
                f"(structured_valid="
                f"{response['structured_validation']['valid']}, "
                f"attempts={response['attempts']})"
            )

        except DailyRequestCapReached as exc:
            checkpoint["status"] = "paused_local_request_cap"
            checkpoint["pause_reason"] = str(exc)
            save_json(OUTPUT_JSON, checkpoint)
            save_csv(checkpoint)
            print(str(exc))
            print(f"Checkpoint saved: {OUTPUT_JSON}")
            break

        except Exception as exc:
            if _is_daily_quota_error(exc):
                checkpoint["status"] = "paused_provider_quota"
                checkpoint["pause_reason"] = (
                    f"{type(exc).__name__}: {exc}"
                )
                save_json(OUTPUT_JSON, checkpoint)
                save_csv(checkpoint)
                print("Provider daily quota reached; checkpoint saved.")
                break

            result_row = {
                "question_number": item["question_number"],
                "question_id": item["question_id"],
                "document_id": item["document_id"],
                "question_text": item["question_text"],
                "retrieved_evidence": item["retrieved_evidence"],
                "dense_rag": {
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            }
            print(f"  ERROR ({type(exc).__name__}: {exc})")

        existing_by_id[item["question_id"]] = result_row
        checkpoint["results"] = [
            existing_by_id[qid]
            for qid in metadata["question_ids"]
            if qid in existing_by_id
        ]
        save_json(OUTPUT_JSON, checkpoint)
        save_csv(checkpoint)

    successful = sum(
        row.get("dense_rag", {}).get("status") == "success"
        for row in checkpoint.get("results", [])
    )
    failed = sum(
        row.get("dense_rag", {}).get("status") == "error"
        for row in checkpoint.get("results", [])
    )
    checkpoint["completed_questions"] = successful
    checkpoint["failed_questions"] = failed
    checkpoint["summary"] = {
        "questions_evaluated": successful,
        "failed_questions": failed,
        "valid_structured_outputs": sum(
            row.get("dense_rag", {})
            .get("structured_validation", {})
            .get("valid") is True
            for row in checkpoint.get("results", [])
        ),
        "mean_latency_seconds": round(
            statistics.mean(
                row["dense_rag"]["latency_seconds"]
                for row in checkpoint.get("results", [])
                if row.get("dense_rag", {}).get("status") == "success"
            ),
            4,
        )
        if successful
        else None,
    }

    if successful == EXPECTED_QUESTIONS and failed == 0:
        checkpoint["status"] = "complete"
    elif checkpoint.get("status") not in {
        "paused_local_request_cap",
        "paused_provider_quota",
    }:
        checkpoint["status"] = "in_progress"

    save_json(OUTPUT_JSON, checkpoint)
    save_csv(checkpoint)

    print(f"\nSuccessful answers: {successful}/{EXPECTED_QUESTIONS}")
    print(f"Failed questions: {failed}")
    print(f"Status: {checkpoint['status']}")
    print(f"JSON output: {OUTPUT_JSON}")
    print(f"CSV output: {OUTPUT_CSV}")
    print_preview(checkpoint, limit=4)

    if checkpoint["status"] == "complete":
        print("PHASE 14 TASK 3: PASS")


if __name__ == "__main__":
    main()