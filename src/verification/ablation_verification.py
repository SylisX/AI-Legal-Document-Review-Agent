from __future__ import annotations

import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_JSON = (
    PROJECT_ROOT
    / "outputs"
    / "phase14_task5_automated_evaluation.json"
)
OUTPUT_CSV = (
    PROJECT_ROOT
    / "outputs"
    / "phase15_task3_verification_ablation.csv"
)
EXPECTED_QUESTIONS = 924


def main() -> None:
    if not INPUT_JSON.exists():
        raise FileNotFoundError(f"Required evaluation file not found: {INPUT_JSON}")

    with INPUT_JSON.open("r", encoding="utf-8") as file:
        artifact = json.load(file)

    if artifact.get("status") != "complete":
        raise ValueError(
            f"Phase 14 Task 5 status is {artifact.get('status')!r}, "
            "not 'complete'."
        )

    if artifact.get("benchmark", {}).get("question_count") != EXPECTED_QUESTIONS:
        raise ValueError("Phase 14 Task 5 does not contain the expected 924 questions.")

    summary = artifact.get("summary", {}).get("eglr_hv")
    if not isinstance(summary, dict):
        raise ValueError("EGLR-HV aggregate results are missing.")

    rows = [
        row
        for row in artifact.get("per_question", [])
        if row.get("condition") == "eglr_hv"
    ]
    if len(rows) != EXPECTED_QUESTIONS:
        raise ValueError(
            f"Expected {EXPECTED_QUESTIONS} EGLR-HV question rows; found {len(rows)}."
        )

    # Both conditions use the same frozen EGLR-HV answers.
    # OFF means NLI labels are not attached; ON reuses Task 5's NLI labels.
    conditions = [
        {
            "scope": "scoped",
            "condition": "Verification OFF",
            "questions": len(rows),
            "generated_citations": summary["generated_citations"],
            "citation_precision_chunk_overlap": (
                summary["citation_precision_chunk_overlap"]
            ),
            "citation_recall_answer_span": (
                summary["citation_recall_answer_span"]
            ),
            "nli_labels_generated": 0,
            "supported_claims": None,
            "partially_supported_claims": None,
            "unsupported_claims": None,
            "unverifiable_claims": None,
            "operational_hallucination_rate": None,
        },
        {
            "scope": "scoped",
            "condition": "Verification ON",
            "questions": len(rows),
            "generated_citations": summary["generated_citations"],
            "citation_precision_chunk_overlap": (
                summary["citation_precision_chunk_overlap"]
            ),
            "citation_recall_answer_span": (
                summary["citation_recall_answer_span"]
            ),
            "nli_labels_generated": summary["claims_evaluated"],
            "supported_claims": summary["supported_claims"],
            "partially_supported_claims": (
                summary["partially_supported_claims"]
            ),
            "unsupported_claims": summary["unsupported_claims"],
            "unverifiable_claims": summary["unverifiable_claims"],
            "operational_hallucination_rate": (
                summary["operational_hallucination_rate"]
            ),
        },
    ]

    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(conditions[0].keys()))
        writer.writeheader()
        writer.writerows(conditions)

    print("VERIFICATION MODULE ABLATION — FROZEN ANSWERS")
    print(f"Questions: {EXPECTED_QUESTIONS}")
    print("Input: saved EGLR-HV Answers")
    print("OFF: same answers, with NLI labels omitted")
    print("ON: same answers, with saved automated NLI labels attached")
    print()
    print(
        f"{'Condition':<20} {'Citations':>10} {'Cite P':>10} "
        f"{'Span R':>10} {'NLI labels':>12} {'Unsupported':>12} "
        f"{'Unverifiable':>13} {'Op. rate':>10}"
    )
    print("-" * 108)

    for row in conditions:
        def show(value: object) -> str:
            return "N/A" if value is None else str(value)

        precision = row["citation_precision_chunk_overlap"]
        span_recall = row["citation_recall_answer_span"]
        rate = row["operational_hallucination_rate"]

        print(
            f"{row['condition']:<20} "
            f"{row['generated_citations']:>10} "
            f"{show(f'{precision:.4f}' if precision is not None else None):>10} "
            f"{show(f'{span_recall:.4f}' if span_recall is not None else None):>10} "
            f"{row['nli_labels_generated']:>12} "
            f"{show(row['unsupported_claims']):>12} "
            f"{show(row['unverifiable_claims']):>13} "
            f"{show(f'{rate:.4f}' if rate is not None else None):>10}"
        )

    print()
    print("Answer text and citations are fixed across these reporting conditions.")
    print("The verifier adds automated labels; this comparison does not measure")
    print("whether those labels are legally correct or reduce unsupported claims.")
    print(f"CSV output: {OUTPUT_CSV}")
    print("PHASE 15 TASK 3: PASS")


if __name__ == "__main__":
    main()