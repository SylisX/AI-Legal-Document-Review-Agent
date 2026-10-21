from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs"

INPUT_PATH = OUTPUT_DIR / "phase16_task1_error_classification.json"
OUTPUT_JSON_PATH = OUTPUT_DIR / "phase16_task3_error_frequency.json"
OUTPUT_CSV_PATH = OUTPUT_DIR / "phase16_task3_error_frequency.csv"

EXPECTED_QUESTIONS = 924
EXPECTED_CONTRACTS = 77

NO_SIGNAL = "No automatic error signal"

CATEGORY_DETAILS = {
    "Retrieval Miss": {
        "evidence_status": "gold_span_screened",
        "interpretation": (
            "No initial scoped Hybrid RRF candidate overlapped a valid gold "
            "answer span. This is a retrieval screening result, not a legal "
            "expert judgment."
        ),
    },
    "Reranker Suppression": {
        "evidence_status": "gold_span_screened",
        "interpretation": (
            "Gold-span-overlapping evidence was in the initial candidate pool "
            "but absent from final top-five evidence. This is a reranking "
            "screening result."
        ),
    },
    "LLM Misinterpretation": {
        "evidence_status": "NLI_candidate_requires_manual_review",
        "interpretation": (
            "Relevant evidence remained in final evidence and automated NLI "
            "screened at least one claim. These cases are candidates, not "
            "independently confirmed generation errors."
        ),
    },
    NO_SIGNAL: {
        "evidence_status": "no_automatic_error_signal",
        "interpretation": (
            "Automated checks did not assign one of the above categories. "
            "This does not establish that the answer is error-free."
        ),
    },
}


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Required input file not found: {path}")
    with path.open("r", encoding="utf-8") as input_file:
        return json.load(input_file)


def main() -> None:
    data = load_json(INPUT_PATH)

    if data.get("status") != "complete":
        raise ValueError("Phase 16 Task 1 input is not marked complete.")

    records = data.get("records")
    if not isinstance(records, list):
        raise ValueError("Task 1 classification JSON has no records list.")

    if len(records) != EXPECTED_QUESTIONS:
        raise ValueError(
            f"Expected {EXPECTED_QUESTIONS} classified questions; "
            f"found {len(records)}."
        )

    question_ids = [str(row.get("question_id", "")) for row in records]
    if any(not question_id for question_id in question_ids):
        raise ValueError("A classification record has no question_id.")
    if len(set(question_ids)) != len(question_ids):
        raise ValueError("Task 1 classification contains duplicate question IDs.")

    contract_ids = {
        str(row.get("document_id", ""))
        for row in records
        if row.get("document_id")
    }
    if len(contract_ids) != EXPECTED_CONTRACTS:
        raise ValueError(
            f"Expected {EXPECTED_CONTRACTS} contracts; found {len(contract_ids)}."
        )

    counts: Counter[str] = Counter()
    verifier_statuses: Counter[str] = Counter()

    for row in records:
        category = row.get("primary_category")
        status = row.get("classification_status")
        verifier_status = str(
            row.get("verifier_error_status", "not_recorded")
        )
        verifier_statuses[verifier_status] += 1

        if category is None:
            if status != "no_automatic_error_signal":
                raise ValueError(
                    f"Unexpected unassigned category status for "
                    f"{row.get('question_id')}: {status}"
                )
            counts[NO_SIGNAL] += 1
        elif category in {
            "Retrieval Miss",
            "Reranker Suppression",
        }:
            if status != "gold_span_screen_confirmed":
                raise ValueError(
                    f"Unexpected gold-span category status for "
                    f"{row.get('question_id')}: {status}"
                )
            counts[category] += 1
        elif category == "LLM Misinterpretation":
            if status != "candidate_requires_manual_review":
                raise ValueError(
                    f"Unexpected NLI candidate status for "
                    f"{row.get('question_id')}: {status}"
                )
            counts[category] += 1
        else:
            raise ValueError(
                f"Unknown primary category for {row.get('question_id')}: "
                f"{category}"
            )

    if sum(counts.values()) != EXPECTED_QUESTIONS:
        raise ValueError(
            "Category counts do not cover the complete benchmark."
        )

    rows: list[dict[str, Any]] = []
    for category in (
        "Retrieval Miss",
        "Reranker Suppression",
        "LLM Misinterpretation",
        NO_SIGNAL,
    ):
        count = counts[category]
        rows.append(
            {
                "category": category,
                "count": count,
                "denominator": EXPECTED_QUESTIONS,
                "percentage": round(100 * count / EXPECTED_QUESTIONS, 2),
                "evidence_status": CATEGORY_DETAILS[category][
                    "evidence_status"
                ],
                "interpretation": CATEGORY_DETAILS[category][
                    "interpretation"
                ],
            }
        )

    # Do not report Verifier Error as zero: the input has no independent
    # reference labels with which to assess it.
    independent_verifier_labels_available = any(
        status not in {
            "not_assessed_no_independent_reference_labels",
            "not_assessed_no_claim_level_labels",
            "not_recorded",
        }
        for status in verifier_statuses
    )

    verifier_row = {
        "category": "Verifier Error",
        "count": None,
        "denominator": EXPECTED_QUESTIONS,
        "percentage": None,
        "evidence_status": (
            "assessed_from_independent_labels"
            if independent_verifier_labels_available
            else "not_assessed"
        ),
        "interpretation": (
            "Independent verifier reference labels are available."
            if independent_verifier_labels_available
            else (
                "Not quantifiable: independent reference judgments are "
                "unavailable. This is not a measured zero."
            )
        ),
    }
    rows.append(verifier_row)

    OUTPUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "phase": 16,
        "task": 3,
        "status": "complete",
        "scope": data.get("scope"),
        "questions_counted": EXPECTED_QUESTIONS,
        "contracts_counted": EXPECTED_CONTRACTS,
        "counting_method": (
            "One mutually exclusive primary classification per question, "
            "using the Phase 16 Task 1 classification status."
        ),
        "no_signal_caution": (
            "No automatic error signal is not evidence that an answer is "
            "error-free."
        ),
        "verifier_error_caution": (
            "Verifier Error is reported as not assessed when independent "
            "reference labels are unavailable; it is not assigned a zero."
        ),
        "verifier_statuses_in_input": dict(verifier_statuses),
        "frequency_distribution": rows,
        "api_calls_made": False,
    }

    OUTPUT_JSON_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    with OUTPUT_CSV_PATH.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as output_file:
        fieldnames = [
            "category",
            "count",
            "denominator",
            "percentage",
            "evidence_status",
            "interpretation",
        ]
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("ERROR FREQUENCY DISTRIBUTION")
    print("---------------------------------------")
    print(f"Questions counted: {EXPECTED_QUESTIONS}")
    print(f"Contracts counted: {EXPECTED_CONTRACTS}")
    print("Counting basis: one primary classification per question")
    print()
    print(f"{'Category':30} {'Count':>8} {'Percent':>10}  Evidence status")
    print("-" * 95)

    for row in rows:
        count_text = "N/A" if row["count"] is None else str(row["count"])
        percent_text = (
            "N/A"
            if row["percentage"] is None
            else f"{row['percentage']:.2f}%"
        )
        print(
            f"{row['category']:30} {count_text:>8} "
            f"{percent_text:>10}  {row['evidence_status']}"
        )

    print()
    print(
        "No automatic error signal does not mean the answer is error-free."
    )
    print(
        "Verifier Error is N/A when independent reference labels are unavailable."
    )
    print(f"JSON output: {OUTPUT_JSON_PATH}")
    print(f"CSV output: {OUTPUT_CSV_PATH}")
    print("No API calls were made.")
    print("PHASE 16 TASK 3: PASS")


if __name__ == "__main__":
    main()