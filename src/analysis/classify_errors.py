from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.reranking.metrics import (
    build_source_paragraph_index,
    chunk_overlaps_answer_span,
    load_json,
    rows_by_question_id,
    validate_gold_answer,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs"

RETRIEVAL_PATH = (
    OUTPUT_DIR
    / "phase11_task4_scope_experiment"
    / "per_query_results.json"
)
RERANK_PATH = (
    OUTPUT_DIR
    / "phase11_task4_scope_experiment"
    / "scoped_reranked_full.json"
)
GENERATION_PATH = OUTPUT_DIR / "phase14_task5_automated_evaluation.json"
CORPUS_PATH = OUTPUT_DIR / "bm25_benchmark_corpus.json"
SCHEMA_PATH = OUTPUT_DIR / "benchmark_schema.json"
PARSED_PATH = OUTPUT_DIR / "cuad_parsed.json"

OUTPUT_JSON_PATH = OUTPUT_DIR / "phase16_task1_error_classification.json"
OUTPUT_CSV_PATH = OUTPUT_DIR / "phase16_task1_error_classification.csv"

EXPECTED_QUESTIONS = 924
EXPECTED_CONTRACTS = 77
FINAL_EVIDENCE_K = 5

TAXONOMY = {
    "Retrieval Miss": (
        "No chunk in the initial scoped Hybrid RRF candidate pool overlaps "
        "a valid gold answer span."
    ),
    "Reranker Suppression": (
        "A gold-span-overlapping chunk is in the initial Hybrid RRF pool, "
        "but none remains in the final top-five reranked evidence."
    ),
    "LLM Misinterpretation": (
        "Relevant evidence reached the generator, but the generated answer "
        "misstates or contradicts it. Automated NLI flags are candidates "
        "for review, not confirmation."
    ),
    "Verifier Error": (
        "An NLI label conflicts with an independent assessment of the "
        "claim and evidence. It cannot be confirmed from the NLI output "
        "alone."
    ),
}


def require_list(value: Any, description: str) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ValueError(f"{description} must be a list.")
    return value


def get_relevant_chunk_ids(
    chunk_ids: set[str],
    answers: list[dict[str, Any]],
    target_document_id: str,
    chunk_index: dict[str, dict[str, Any]],
    source_paragraphs: dict[tuple[str, int], str],
) -> set[str]:
    relevant: set[str] = set()

    for chunk_id in chunk_ids:
        chunk = chunk_index.get(chunk_id)
        if chunk is None:
            raise ValueError(f"Candidate chunk is missing from corpus: {chunk_id}")

        if any(
            chunk_overlaps_answer_span(
                answer=answer,
                chunk=chunk,
                target_document_id=target_document_id,
                source_paragraphs=source_paragraphs,
            )
            for answer in answers
        ):
            relevant.add(chunk_id)

    return relevant


def normalize_groundedness(value: Any) -> str:
    return " ".join(str(value or "").strip().casefold().split())


def classify_question(
    *,
    question_id: str,
    retrieval_row: dict[str, Any],
    rerank_row: dict[str, Any],
    generation_row: dict[str, Any],
    answers: list[dict[str, Any]],
    chunk_index: dict[str, dict[str, Any]],
    source_paragraphs: dict[tuple[str, int], str],
) -> dict[str, Any]:
    document_id = str(retrieval_row["document_id"])

    if str(rerank_row.get("document_id")) != document_id:
        raise ValueError(
            f"Document mismatch between retrieval and reranking for {question_id}."
        )
    if str(generation_row.get("document_id")) != document_id:
        raise ValueError(
            f"Document mismatch between retrieval and generation for {question_id}."
        )
    if not answers:
        raise ValueError(f"No valid gold answer spans for {question_id}.")

    hybrid_method = retrieval_row.get("methods", {}).get("scoped_hybrid")
    if not isinstance(hybrid_method, dict):
        raise ValueError(f"Missing scoped Hybrid RRF data for {question_id}.")

    hybrid_candidates = require_list(
        hybrid_method.get("top_50"),
        f"Hybrid RRF candidates for {question_id}",
    )
    candidate_ids = {
        str(candidate.get("chunk_id", ""))
        for candidate in hybrid_candidates
    }
    if "" in candidate_ids:
        raise ValueError(f"Hybrid RRF candidate has no chunk ID for {question_id}.")

    rerank_input_ids = {
        str(chunk_id)
        for chunk_id in rerank_row.get("input_candidate_ids", [])
    }
    if candidate_ids != rerank_input_ids:
        raise ValueError(
            f"Cross-Encoder input pool does not match Hybrid RRF for {question_id}."
        )

    final_evidence = require_list(
        rerank_row.get("top_5_evidence"),
        f"Final reranked evidence for {question_id}",
    )
    if len(final_evidence) > FINAL_EVIDENCE_K:
        raise ValueError(
            f"More than {FINAL_EVIDENCE_K} final evidence chunks for {question_id}."
        )

    final_evidence_ids = {
        str(item.get("chunk_id", ""))
        for item in final_evidence
    }
    if "" in final_evidence_ids:
        raise ValueError(
            f"Final evidence item has no chunk ID for {question_id}."
        )
    if not final_evidence_ids.issubset(candidate_ids):
        raise ValueError(
            f"Final evidence includes a chunk outside the input pool for {question_id}."
        )

    relevant_candidate_ids = get_relevant_chunk_ids(
        chunk_ids=candidate_ids,
        answers=answers,
        target_document_id=document_id,
        chunk_index=chunk_index,
        source_paragraphs=source_paragraphs,
    )
    relevant_final_ids = get_relevant_chunk_ids(
        chunk_ids=final_evidence_ids,
        answers=answers,
        target_document_id=document_id,
        chunk_index=chunk_index,
        source_paragraphs=source_paragraphs,
    )

    claim_details = generation_row.get("claim_details") or []
    groundedness_labels = [
        normalize_groundedness(claim.get("groundedness"))
        for claim in claim_details
    ]
    unsupported_count = sum(
        label == "unsupported" for label in groundedness_labels
    )
    partial_count = sum(
        label in {"partially supported", "partially_supported"}
        for label in groundedness_labels
    )
    unverifiable_count = sum(
        label == "unverifiable" for label in groundedness_labels
    )

    candidate_categories: list[str] = []
    primary_category: str | None = None
    classification_status: str
    rationale: str

    if not relevant_candidate_ids:
        primary_category = "Retrieval Miss"
        classification_status = "gold_span_screen_confirmed"
        rationale = (
            "No initial scoped Hybrid RRF candidate overlaps a valid "
            "gold answer span."
        )
    elif not relevant_final_ids:
        primary_category = "Reranker Suppression"
        classification_status = "gold_span_screen_confirmed"
        rationale = (
            "The initial Hybrid RRF pool contains gold-span-overlapping "
            "evidence, but the final top-five reranked evidence does not."
        )
    elif unsupported_count or partial_count:
        primary_category = "LLM Misinterpretation"
        candidate_categories.append("LLM Misinterpretation")
        classification_status = "candidate_requires_manual_review"
        rationale = (
            "Gold-span-overlapping evidence remains in the final evidence, "
            "and automated NLI marked at least one generated claim as "
            "unsupported or partially supported. This is a screening signal, "
            "not a confirmed generation error."
        )
    else:
        classification_status = "no_automatic_error_signal"
        rationale = (
            "The available automated checks did not identify a retrieval "
            "miss, reranker suppression, or an NLI-screened generation "
            "candidate. This does not prove the answer is error-free."
        )

    if primary_category in {"Retrieval Miss", "Reranker Suppression"}:
        candidate_categories.append(primary_category)

    if not claim_details:
        verifier_status = "not_assessed_no_claim_level_labels"
    else:
        verifier_status = (
            "not_assessed_no_independent_reference_labels"
        )

    return {
        "question_id": question_id,
        "document_id": document_id,
        "primary_category": primary_category,
        "classification_status": classification_status,
        "candidate_categories": candidate_categories,
        "rationale": rationale,
        "initial_candidate_count": len(candidate_ids),
        "gold_span_overlap_count_in_initial_pool": len(relevant_candidate_ids),
        "gold_span_overlap_ids_in_initial_pool": sorted(relevant_candidate_ids),
        "final_reranked_evidence_count": len(final_evidence_ids),
        "gold_span_overlap_count_in_final_evidence": len(relevant_final_ids),
        "gold_span_overlap_ids_in_final_evidence": sorted(relevant_final_ids),
        "automated_nli_claim_counts": {
            "claims_with_labels": len(claim_details),
            "unsupported": unsupported_count,
            "partially_supported": partial_count,
            "unverifiable": unverifiable_count,
        },
        "verifier_error_status": verifier_status,
        "verifier_error_note": (
            "Verifier Error is not automatically assigned. It requires "
            "an independent reference judgment for the claim-evidence pair."
        ),
    }


def main() -> None:
    retrieval_rows = require_list(
        load_json(RETRIEVAL_PATH),
        "Saved Phase 11 retrieval results",
    )
    rerank_data = load_json(RERANK_PATH)
    rerank_rows = require_list(
        rerank_data.get("results"),
        "Saved scoped reranking results",
    )
    generation_data = load_json(GENERATION_PATH)
    generation_rows = require_list(
        generation_data.get("per_question"),
        "Saved Phase 14 per-question evaluation",
    )
    corpus_data = load_json(CORPUS_PATH)
    schema_data = load_json(SCHEMA_PATH)
    parsed_data = load_json(PARSED_PATH)

    retrieval_by_id = rows_by_question_id(
        retrieval_rows,
        "Phase 11 retrieval results",
    )
    rerank_by_id = rows_by_question_id(
        rerank_rows,
        "Scoped reranking results",
    )

    generation_eglr_rows = [
        row
        for row in generation_rows
        if row.get("condition") == "eglr_hv"
    ]
    generation_by_id = rows_by_question_id(
        generation_eglr_rows,
        "Phase 14 EGLR-HV evaluation",
    )

    expected_ids = set(retrieval_by_id)
    if len(expected_ids) != EXPECTED_QUESTIONS:
        raise ValueError(
            f"Expected {EXPECTED_QUESTIONS} questions; found {len(expected_ids)}."
        )
    if set(rerank_by_id) != expected_ids:
        raise ValueError("Reranking questions do not match retrieval questions.")
    if set(generation_by_id) != expected_ids:
        raise ValueError("EGLR-HV evaluation questions do not match retrieval questions.")

    document_ids = {
        str(row.get("document_id"))
        for row in retrieval_by_id.values()
    }
    if len(document_ids) != EXPECTED_CONTRACTS:
        raise ValueError(
            f"Expected {EXPECTED_CONTRACTS} contracts; found {len(document_ids)}."
        )

    source_paragraphs = build_source_paragraph_index(parsed_data)

    answers_by_question: dict[str, list[dict[str, Any]]] = {}
    for answer in schema_data.get("ground_truth_answers", []):
        if answer.get("answer_status") != "valid":
            continue

        question_id = str(answer.get("question_id"))
        if question_id not in expected_ids:
            continue

        validate_gold_answer(answer, source_paragraphs)
        answers_by_question.setdefault(question_id, []).append(answer)

    chunks = corpus_data.get("chunks")
    if not isinstance(chunks, list):
        raise ValueError("Benchmark corpus does not contain a chunks list.")

    chunk_index: dict[str, dict[str, Any]] = {}
    for chunk in chunks:
        chunk_id = str(chunk.get("chunk_id", ""))
        if not chunk_id:
            raise ValueError("A corpus chunk is missing its chunk_id.")
        if chunk_id in chunk_index:
            raise ValueError(f"Duplicate corpus chunk ID: {chunk_id}")
        chunk_index[chunk_id] = chunk

    records: list[dict[str, Any]] = []
    for question_id, retrieval_row in retrieval_by_id.items():
        generation_row = generation_by_id[question_id]
        if generation_row.get("generation_status") != "success":
            raise ValueError(
                f"EGLR-HV generation did not succeed for {question_id}."
            )

        records.append(
            classify_question(
                question_id=question_id,
                retrieval_row=retrieval_row,
                rerank_row=rerank_by_id[question_id],
                generation_row=generation_row,
                answers=answers_by_question.get(question_id, []),
                chunk_index=chunk_index,
                source_paragraphs=source_paragraphs,
            )
        )

    # Do not print category totals here; frequency analysis is Phase 16 Task 3.
    OUTPUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "phase": 16,
        "task": 1,
        "status": "complete",
        "scope": "scoped EGLR-HV review pipeline",
        "questions_classified": len(records),
        "contracts": len(document_ids),
        "taxonomy": TAXONOMY,
        "classification_policy": (
            "Retrieval and reranker categories are screened against valid "
            "gold-span overlap. NLI-based LLM Misinterpretation is a "
            "candidate requiring manual confirmation. Verifier Error is "
            "not assigned without independent reference labels."
        ),
        "records": records,
        "api_calls_made": False,
    }
    OUTPUT_JSON_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    csv_fields = (
        "question_id",
        "document_id",
        "primary_category",
        "classification_status",
        "candidate_categories",
        "rationale",
        "initial_candidate_count",
        "gold_span_overlap_count_in_initial_pool",
        "gold_span_overlap_count_in_final_evidence",
        "unsupported_nli_claims",
        "partially_supported_nli_claims",
        "unverifiable_nli_claims",
        "verifier_error_status",
    )
    with OUTPUT_CSV_PATH.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as output_file:
        writer = csv.DictWriter(output_file, fieldnames=csv_fields)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "question_id": record["question_id"],
                    "document_id": record["document_id"],
                    "primary_category": record["primary_category"] or "",
                    "classification_status": record["classification_status"],
                    "candidate_categories": "; ".join(
                        record["candidate_categories"]
                    ),
                    "rationale": record["rationale"],
                    "initial_candidate_count": record["initial_candidate_count"],
                    "gold_span_overlap_count_in_initial_pool": record[
                        "gold_span_overlap_count_in_initial_pool"
                    ],
                    "gold_span_overlap_count_in_final_evidence": record[
                        "gold_span_overlap_count_in_final_evidence"
                    ],
                    "unsupported_nli_claims": record[
                        "automated_nli_claim_counts"
                    ]["unsupported"],
                    "partially_supported_nli_claims": record[
                        "automated_nli_claim_counts"
                    ]["partially_supported"],
                    "unverifiable_nli_claims": record[
                        "automated_nli_claim_counts"
                    ]["unverifiable"],
                    "verifier_error_status": record["verifier_error_status"],
                }
            )

    print("ERROR CLASSIFICATION")
    print("---------------------------------------")
    print(f"Questions classified: {len(records)}")
    print(f"Contracts: {len(document_ids)}")
    print("Retrieval and reranker labels use valid gold-span overlap.")
    print("NLI-screened LLM cases remain candidates until manually reviewed.")
    print("Verifier errors are not confirmed without independent labels.")
    print("\nSample classifications")
    for index, record in enumerate(records[:4], start=1):
        category = record["primary_category"] or "No automatic error signal"
        print(f"{index}. {record['question_id']}")
        print(f"   Category: {category}")
        print(f"   Status: {record['classification_status']}")
        print(f"   Basis: {record['rationale']}")

    print(f"\nJSON output: {OUTPUT_JSON_PATH}")
    print(f"CSV output: {OUTPUT_CSV_PATH}")
    print("No API calls were made.")
    print("PHASE 16 TASK 1: PASS")


if __name__ == "__main__":
    main()