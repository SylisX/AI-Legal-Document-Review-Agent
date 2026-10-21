from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs"

CLASSIFICATION_PATH = OUTPUT_DIR / "phase16_task1_error_classification.json"
GENERATION_PATH = OUTPUT_DIR / "phase14_task5_automated_evaluation.json"
BENCHMARK_PATH = OUTPUT_DIR / "phase11_task4_gemini_scoped_full_results.json"
RERANK_PATH = (
    OUTPUT_DIR
    / "phase11_task4_scope_experiment"
    / "scoped_reranked_full.json"
)
CORPUS_PATH = OUTPUT_DIR / "bm25_benchmark_corpus.json"
SCHEMA_PATH = OUTPUT_DIR / "benchmark_schema.json"

OUTPUT_JSON_PATH = OUTPUT_DIR / "phase16_task2_representative_failures.json"
OUTPUT_CSV_PATH = OUTPUT_DIR / "phase16_task2_representative_failures.csv"

TARGET_PER_CATEGORY = 10
SAMPLES_PER_CATEGORY = 3
EXPECTED_TOTAL = 30
MAX_QUOTE_CHARS = 700

SELECTED_CATEGORIES = (
    "Retrieval Miss",
    "Reranker Suppression",
    "LLM Misinterpretation",
)


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Required input file not found: {path}")
    with path.open("r", encoding="utf-8") as input_file:
        return json.load(input_file)


def rows_by_question_id(
    rows: list[dict[str, Any]],
    description: str,
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        question_id = str(row.get("question_id", ""))
        if not question_id:
            raise ValueError(f"{description} contains a row without question_id.")
        if question_id in result:
            raise ValueError(
                f"{description} contains duplicate question_id: {question_id}"
            )
        result[question_id] = row
    return result


def parse_generated_review(
    benchmark_row: dict[str, Any],
) -> dict[str, Any]:
    condition = benchmark_row.get("conditions", {}).get("eglr_hv")
    if not isinstance(condition, dict):
        raise ValueError(
            f"Missing saved EGLR-HV answer for "
            f"{benchmark_row.get('question_id')}."
        )

    structured = condition.get("structured_validation")
    if isinstance(structured, dict) and isinstance(
        structured.get("review"), dict
    ):
        return structured["review"]

    raw_content = condition.get("raw_content")
    if isinstance(raw_content, str):
        try:
            parsed = json.loads(raw_content)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "Could not parse saved EGLR-HV output for "
                f"{benchmark_row.get('question_id')}."
            ) from exc
        if isinstance(parsed, dict):
            return parsed

    raise ValueError(
        f"No structured EGLR-HV review available for "
        f"{benchmark_row.get('question_id')}."
    )


def exact_excerpt(text: str, target: str | None = None) -> str:
    """Return an exact, contiguous substring of the supplied source text."""
    if not text:
        return ""

    if target:
        start = text.casefold().find(target.casefold())
        if start >= 0:
            left = max(0, start - 220)
            right = min(len(text), start + len(target) + 400)
            return text[left:right]

    return text[:MAX_QUOTE_CHARS]


def answer_quotes_for_question(
    question_id: str,
    answers_by_question: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    quotes = []
    for answer in answers_by_question.get(question_id, []):
        text = str(answer.get("text", "")).strip()
        if text:
            quotes.append(
                {
                    "quote": text,
                    "source": "valid benchmark gold answer span",
                    "answer_id": answer.get("answer_id"),
                    "paragraph_index": answer.get("paragraph_index"),
                    "char_start": answer.get("char_start"),
                    "char_end": answer.get("char_end"),
                }
            )
    return quotes


def choose_flagged_claim(
    evaluation_row: dict[str, Any],
    review: dict[str, Any],
) -> dict[str, Any] | None:
    """Pair an NLI-screened claim with its saved generated claim text."""
    details = evaluation_row.get("claim_details") or []
    atomic_claims = review.get("atomic_claims") or []

    flagged = [
        detail
        for detail in details
        if "unsupported" in str(detail.get("groundedness", "")).casefold()
        or "partial" in str(detail.get("groundedness", "")).casefold()
    ]
    if not flagged:
        return None

    detail = flagged[0]
    detail_claim = str(detail.get("claim", "")).strip()

    matching_atomic = next(
        (
            claim
            for claim in atomic_claims
            if str(claim.get("claim", "")).strip() == detail_claim
        ),
        None,
    )

    if matching_atomic is None:
        matching_atomic = next(
            (
                claim
                for claim in atomic_claims
                if str(claim.get("claim", "")).strip()
            ),
            None,
        )

    return {
        "quote": detail_claim,
        "automated_nli_label": detail.get("groundedness"),
        "automated_nli_reason": detail.get("reason"),
        "cited_evidence_ids": (
            matching_atomic.get("cited_evidence_ids", [])
            if matching_atomic
            else []
        ),
        "review_status": (
            "NLI screening candidate; not independently human-confirmed"
        ),
    }


def source_quotes_for_case(
    *,
    category: str,
    classification: dict[str, Any],
    rerank_row: dict[str, Any],
    chunks_by_id: dict[str, dict[str, Any]],
    gold_answers: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if category == "Retrieval Miss":
        # A miss has no gold-span-overlapping retrieved chunk. Show what the
        # final retrieval/reranking stage actually supplied instead.
        top_five = rerank_row.get("top_5_evidence") or []
        chunk_ids = [
            str(item.get("chunk_id", ""))
            for item in top_five
            if item.get("chunk_id")
        ]
    elif category == "Reranker Suppression":
        # Show the initially retrieved chunks that contained gold-span text.
        chunk_ids = classification.get(
            "gold_span_overlap_ids_in_initial_pool", []
        )
    else:
        # Show relevant evidence that reached generation for the NLI candidate.
        chunk_ids = classification.get(
            "gold_span_overlap_ids_in_final_evidence", []
        )

    target_quote = next(
        (
            str(answer.get("text", "")).strip()
            for answer in gold_answers
            if str(answer.get("text", "")).strip()
        ),
        None,
    )

    quotes: list[dict[str, Any]] = []
    for chunk_id in chunk_ids[:2]:
        chunk = chunks_by_id.get(str(chunk_id))
        if not chunk:
            raise ValueError(f"Referenced evidence chunk is missing: {chunk_id}")

        quotes.append(
            {
                "quote": exact_excerpt(
                    str(chunk.get("text", "")),
                    target_quote if category != "Retrieval Miss" else None,
                ),
                "source": "verbatim benchmark corpus chunk",
                "chunk_id": chunk_id,
                "paragraph_index": chunk.get("paragraph_index"),
                "document_id": chunk.get("document_id"),
            }
        )

    return quotes


def select_diverse(
    rows: list[dict[str, Any]],
    count: int,
) -> list[dict[str, Any]]:
    """Choose cases across contracts first, then fill remaining slots."""
    by_document: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_document[str(row.get("document_id", ""))].append(row)

    for document_rows in by_document.values():
        document_rows.sort(key=lambda row: str(row["question_id"]))

    selected: list[dict[str, Any]] = []
    document_ids = sorted(by_document)
    max_rows_for_any_document = max(
        (len(rows_for_document) for rows_for_document in by_document.values()),
        default=0,
    )

    for round_index in range(max_rows_for_any_document):
        for document_id in document_ids:
            document_rows = by_document[document_id]
            if round_index < len(document_rows):
                selected.append(document_rows[round_index])
                if len(selected) == count:
                    return selected

    return selected


def main() -> None:
    classification_data = load_json(CLASSIFICATION_PATH)
    generation_data = load_json(GENERATION_PATH)
    benchmark_data = load_json(BENCHMARK_PATH)
    rerank_data = load_json(RERANK_PATH)
    corpus_data = load_json(CORPUS_PATH)
    schema_data = load_json(SCHEMA_PATH)

    if classification_data.get("status") != "complete":
        raise ValueError("Phase 16 Task 1 classification is not marked complete.")

    classifications = classification_data.get("records")
    evaluations = generation_data.get("per_question")
    benchmark_rows = benchmark_data.get("results")
    rerank_rows = rerank_data.get("results")
    chunks = corpus_data.get("chunks")

    if not isinstance(classifications, list):
        raise ValueError("Task 1 classification JSON has no records list.")
    if not isinstance(evaluations, list):
        raise ValueError("Phase 14 evaluation JSON has no per_question list.")
    if not isinstance(benchmark_rows, list):
        raise ValueError("Phase 11 benchmark JSON has no results list.")
    if not isinstance(rerank_rows, list):
        raise ValueError("Saved scoped reranking data has no results list.")
    if not isinstance(chunks, list):
        raise ValueError("Benchmark corpus JSON has no chunks list.")

    classification_by_id = rows_by_question_id(
        classifications, "Phase 16 Task 1 classification"
    )
    eglr_evaluations = [
        row for row in evaluations if row.get("condition") == "eglr_hv"
    ]
    evaluation_by_id = rows_by_question_id(
        eglr_evaluations, "Phase 14 EGLR-HV evaluation"
    )
    benchmark_by_id = rows_by_question_id(
        benchmark_rows, "Phase 11 benchmark"
    )
    rerank_by_id = rows_by_question_id(
        rerank_rows, "Saved scoped reranking results"
    )

    expected_ids = set(classification_by_id)
    if expected_ids != set(evaluation_by_id):
        raise ValueError(
            "Task 1 classifications and EGLR-HV evaluation questions do not match."
        )
    if expected_ids != set(benchmark_by_id):
        raise ValueError(
            "Task 1 classifications and Phase 11 benchmark questions do not match."
        )
    if expected_ids != set(rerank_by_id):
        raise ValueError(
            "Task 1 classifications and reranking results do not match."
        )

    chunks_by_id: dict[str, dict[str, Any]] = {}
    for chunk in chunks:
        chunk_id = str(chunk.get("chunk_id", ""))
        if not chunk_id or chunk_id in chunks_by_id:
            raise ValueError("Corpus contains a missing or duplicate chunk_id.")
        chunks_by_id[chunk_id] = chunk

    answers_by_question: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for answer in schema_data.get("ground_truth_answers", []):
        if answer.get("answer_status") == "valid":
            answers_by_question[str(answer.get("question_id"))].append(answer)

    candidates_by_category: dict[str, list[dict[str, Any]]] = {
        category: [] for category in SELECTED_CATEGORIES
    }

    for question_id, classification in classification_by_id.items():
        category = classification.get("primary_category")
        if category not in candidates_by_category:
            continue

        evaluation = evaluation_by_id[question_id]
        benchmark_row = benchmark_by_id[question_id]
        review = parse_generated_review(benchmark_row)

        flagged_claim = None
        if category == "LLM Misinterpretation":
            flagged_claim = choose_flagged_claim(evaluation, review)
            if flagged_claim is None:
                continue

        summary = str(review.get("review_summary", "")).strip()
        atomic_claims = review.get("atomic_claims") or []
        if not summary and not atomic_claims:
            continue

        gold_answers = answers_by_question.get(question_id, [])
        source_quotes = source_quotes_for_case(
            category=category,
            classification=classification,
            rerank_row=rerank_by_id[question_id],
            chunks_by_id=chunks_by_id,
            gold_answers=gold_answers,
        )

        candidates_by_category[category].append(
            {
                "question_id": question_id,
                "document_id": classification["document_id"],
                "failure_category": category,
                "classification_status": classification.get(
                    "classification_status"
                ),
                "screening_rationale": classification.get("rationale"),
                "question_text": benchmark_row.get("question_text"),
                "generated_answer_quote": summary or None,
                "generated_claim_quote": flagged_claim,
                "gold_answer_quotes": answer_quotes_for_question(
                    question_id, answers_by_question
                ),
                "contract_evidence_quotes": source_quotes,
                "retrieval_screen": {
                    "gold_span_overlap_count_in_initial_pool": classification.get(
                        "gold_span_overlap_count_in_initial_pool"
                    ),
                    "gold_span_overlap_count_in_final_evidence": classification.get(
                        "gold_span_overlap_count_in_final_evidence"
                    ),
                },
            }
        )

    selected: list[dict[str, Any]] = []
    selected_by_category: dict[str, int] = {}

    for category in SELECTED_CATEGORIES:
        chosen = select_diverse(
            candidates_by_category[category],
            TARGET_PER_CATEGORY,
        )
        if len(chosen) < TARGET_PER_CATEGORY:
            raise ValueError(
                f"Only {len(chosen)} usable {category} cases were found; "
                f"{TARGET_PER_CATEGORY} are required."
            )
        selected.extend(chosen)
        selected_by_category[category] = len(chosen)

    if len(selected) != EXPECTED_TOTAL:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL} representative cases; selected "
            f"{len(selected)}."
        )

    for number, case in enumerate(selected, start=1):
        case["case_number"] = number

    OUTPUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "phase": 16,
        "task": 2,
        "status": "complete",
        "selection_method": (
            "Ten cases per automatically screened category, prioritizing "
            "contract diversity. Cases are screening examples, not legal "
            "expert annotations."
        ),
        "questions_in_source_benchmark": len(classification_by_id),
        "representative_cases_selected": len(selected),
        "selected_cases_by_category": selected_by_category,
        "verbatim_quote_policy": (
            "Generated text is copied from saved benchmark answers. "
            "Contract and gold-answer quotations are exact substrings from "
            "the saved corpus and benchmark annotations."
        ),
        "manual_review_note": (
            "LLM Misinterpretation entries are NLI-screened candidates and "
            "are not independently human-confirmed. No Verifier Error cases "
            "are asserted without independent labels."
        ),
        "cases": selected,
        "api_calls_made": False,
    }

    OUTPUT_JSON_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    csv_fields = [
        "case_number",
        "question_id",
        "document_id",
        "failure_category",
        "classification_status",
        "screening_rationale",
        "question_text",
        "generated_answer_quote",
        "generated_claim_quote",
        "gold_answer_quotes",
        "contract_evidence_quotes",
        "retrieval_screen",
    ]
    with OUTPUT_CSV_PATH.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as output_file:
        writer = csv.DictWriter(output_file, fieldnames=csv_fields)
        writer.writeheader()
        for case in selected:
            writer.writerow(
                {
                    **case,
                    "gold_answer_quotes": json.dumps(
                        case["gold_answer_quotes"], ensure_ascii=False
                    ),
                    "contract_evidence_quotes": json.dumps(
                        case["contract_evidence_quotes"], ensure_ascii=False
                    ),
                    "retrieval_screen": json.dumps(
                        case["retrieval_screen"], ensure_ascii=False
                    ),
                    "generated_claim_quote": json.dumps(
                        case["generated_claim_quote"], ensure_ascii=False
                    ),
                }
            )

    print("REPRESENTATIVE FAILURE CASES")
    print("---------------------------------------")
    print(f"Benchmark questions screened: {len(classification_by_id)}")
    print(f"Cases selected: {len(selected)}")
    for category in SELECTED_CATEGORIES:
        print(f"{category}: {selected_by_category[category]}")

    print(f"\nSample cases — {SAMPLES_PER_CATEGORY} per category")
    sample_number = 1
    for category in SELECTED_CATEGORIES:
        category_cases = [
            case
            for case in selected
            if case["failure_category"] == category
        ][:SAMPLES_PER_CATEGORY]

        print(f"\n{category}")
        for case in category_cases:
            print(f"\n{sample_number}. {case['question_id']}")
            print(f"Question: {case['question_text']}")

            if case["generated_claim_quote"]:
                claim = case["generated_claim_quote"]
                print(f"Claim quote: {claim['quote']}")
                print(
                    "Automated NLI label: "
                    f"{claim['automated_nli_label']} "
                    "(screening candidate; not independently confirmed)"
                )
            elif case["generated_answer_quote"]:
                print(f"Answer quote: {case['generated_answer_quote']}")

            if case["gold_answer_quotes"]:
                print(
                    "Gold answer quote: "
                    f"{case['gold_answer_quotes'][0]['quote']}"
                )

            for quote in case["contract_evidence_quotes"][:1]:
                print(
                    f"Retrieved contract quote ({quote['chunk_id']}): "
                    f"{quote['quote']}"
                )

            sample_number += 1

    print(f"\nJSON output: {OUTPUT_JSON_PATH}")
    print(f"CSV output: {OUTPUT_CSV_PATH}")
    print("No API calls were made.")
    print("PHASE 16 TASK 2: PASS")


if __name__ == "__main__":
    main()