from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

TASK1_CSV = OUTPUTS_DIR / "phase15_task1_retrieval_ablation.csv"
TASK2_CSV = OUTPUTS_DIR / "phase15_task2_reranking_ablation.csv"
TASK3_CSV = OUTPUTS_DIR / "phase15_task3_verification_ablation.csv"
OUTPUT_CSV = OUTPUTS_DIR / "phase15_task4_ablation_matrix.csv"

EXPECTED_QUESTIONS = 924
K_VALUES = (1, 5, 10)

FIELDS = (
    "ablation",
    "scope",
    "condition",
    "questions_evaluated",
    "cutoff",
    "precision",
    "recall",
    "f1",
    "span_recall",
    "ndcg",
    "mrr",
    "generated_citations",
    "citation_precision_chunk_overlap",
    "citation_recall_answer_span",
    "nli_labels_generated",
    "supported_claims",
    "partially_supported_claims",
    "unsupported_claims",
    "unverifiable_claims",
    "operational_hallucination_rate",
    "interpretation",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Required input file not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def check_question_count(
    row: dict[str, str],
    field: str,
    label: str,
) -> None:
    count = int(row[field])
    if count != EXPECTED_QUESTIONS:
        raise ValueError(
            f"{label} contains {count} questions; expected "
            f"{EXPECTED_QUESTIONS}."
        )


def make_row(**values: Any) -> dict[str, Any]:
    row = {field: "" for field in FIELDS}
    row.update(values)
    return row


def format_metric(value: Any) -> str:
    if value is None or value == "":
        return "N/A"
    return f"{float(value):.4f}"


def format_count(value: Any) -> str:
    if value is None or value == "":
        return "N/A"
    return str(int(float(value)))


def main() -> None:
    task1_rows = read_csv(TASK1_CSV)
    task2_rows = read_csv(TASK2_CSV)
    task3_rows = read_csv(TASK3_CSV)

    expected_retrieval_methods = {"BM25", "Dense", "Hybrid RRF"}
    if {row["method"] for row in task1_rows} != expected_retrieval_methods:
        raise ValueError(
            "Retrieval ablation input must contain BM25, Dense, and Hybrid RRF."
        )

    expected_reranking_conditions = {
        "Hybrid RRF without Cross-Encoder",
        "Hybrid RRF with Cross-Encoder",
        "Change (with minus without)",
    }
    if {row["condition"] for row in task2_rows} != expected_reranking_conditions:
        raise ValueError("Reranking ablation input is missing a condition.")

    expected_verification_conditions = {
        "Verification OFF",
        "Verification ON",
    }
    if {row["condition"] for row in task3_rows} != expected_verification_conditions:
        raise ValueError("Verification ablation input is missing a condition.")

    matrix: list[dict[str, Any]] = []

    # Scoped retrieval method comparison.
    for source in task1_rows:
        check_question_count(
            source,
            "questions_evaluated",
            f"Retrieval method {source['method']}",
        )
        if source["scope"].strip().casefold() != "scoped":
            raise ValueError(
                f"Expected scoped retrieval results for {source['method']}."
            )

        for k in K_VALUES:
            matrix.append(
                make_row(
                    ablation="Retrieval method",
                    scope=source["scope"],
                    condition=source["method"],
                    questions_evaluated=EXPECTED_QUESTIONS,
                    cutoff=f"@{k}",
                    precision=source[f"Precision@{k}"],
                    recall=source[f"Recall@{k}"],
                    f1=source[f"F1@{k}"],
                    span_recall=source[f"SpanRecall@{k}"],
                    ndcg=source[f"nDCG@{k}"],
                    mrr=source["MRR"],
                    interpretation=(
                        "Scoped retrieval metrics; MRR is cutoff-independent."
                    ),
                )
            )

    # Hybrid RRF ranking compared with Cross-Encoder reranking.
    for source in task2_rows:
        check_question_count(
            source,
            "questions_evaluated",
            f"Reranking condition {source['condition']}",
        )
        if source["scope"].strip().casefold() != "scoped":
            raise ValueError(
                f"Expected scoped reranking results for {source['condition']}."
            )

        for k in K_VALUES:
            matrix.append(
                make_row(
                    ablation="Cross-Encoder reranking",
                    scope=source["scope"],
                    condition=source["condition"],
                    questions_evaluated=EXPECTED_QUESTIONS,
                    cutoff=f"@{k}",
                    precision=source[f"Precision@{k}"],
                    recall=source[f"Recall@{k}"],
                    f1=source[f"F1@{k}"],
                    span_recall=source[f"SpanRecall@{k}"],
                    ndcg=source[f"nDCG@{k}"],
                    mrr=source["MRR"],
                    interpretation=(
                        "Change is Cross-Encoder minus Hybrid RRF."
                        if source["condition"] == "Change (with minus without)"
                        else "Scoped reranking comparison."
                    ),
                )
            )

    # Same frozen answers with NLI labels omitted or attached.
    for source in task3_rows:
        check_question_count(
            source,
            "questions",
            f"Verification condition {source['condition']}",
        )
        if source["scope"].strip().casefold() != "scoped":
            raise ValueError(
                f"Expected scoped verification results for {source['condition']}."
            )

        matrix.append(
            make_row(
                ablation="Verification annotation",
                scope=source["scope"],
                condition=source["condition"],
                questions_evaluated=EXPECTED_QUESTIONS,
                cutoff="N/A",
                generated_citations=source["generated_citations"],
                citation_precision_chunk_overlap=(
                    source["citation_precision_chunk_overlap"]
                ),
                citation_recall_answer_span=(
                    source["citation_recall_answer_span"]
                ),
                nli_labels_generated=source["nli_labels_generated"],
                supported_claims=source["supported_claims"],
                partially_supported_claims=(
                    source["partially_supported_claims"]
                ),
                unsupported_claims=source["unsupported_claims"],
                unverifiable_claims=source["unverifiable_claims"],
                operational_hallucination_rate=(
                    source["operational_hallucination_rate"]
                ),
                interpretation=(
                    "Same saved answers; OFF omits NLI labels, ON attaches "
                    "automated labels. This does not measure answer improvement."
                ),
            )
        )

    retrieval_rows = [
        row
        for row in matrix
        if row["ablation"] in {
            "Retrieval method",
            "Cross-Encoder reranking",
        }
    ]
    verification_rows = [
        row for row in matrix
        if row["ablation"] == "Verification annotation"
    ]

    if len(retrieval_rows) != 18 or len(verification_rows) != 2:
        raise ValueError(
            "Ablation matrix row check failed: expected 18 retrieval/reranking "
            f"rows and 2 verification rows; found {len(retrieval_rows)} and "
            f"{len(verification_rows)}."
        )

    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(matrix)

    print("COMPREHENSIVE ABLATION MATRIX")
    print(f"Questions per condition: {EXPECTED_QUESTIONS}")
    print(f"Matrix rows: {len(matrix)}")
    print()
    print("RETRIEVAL AND RERANKING METRICS")
    print(
        f"{'Ablation':<28} {'Condition':<43} {'K':>4} "
        f"{'P':>8} {'R':>8} {'F1':>8} {'SpanR':>8} {'nDCG':>8} {'MRR':>8}"
    )
    print("-" * 125)

    for row in retrieval_rows:
        print(
            f"{row['ablation']:<28} "
            f"{row['condition']:<43} "
            f"{row['cutoff']:>4} "
            f"{format_metric(row['precision']):>8} "
            f"{format_metric(row['recall']):>8} "
            f"{format_metric(row['f1']):>8} "
            f"{format_metric(row['span_recall']):>8} "
            f"{format_metric(row['ndcg']):>8} "
            f"{format_metric(row['mrr']):>8}"
        )

    print()
    print("VERIFICATION ANNOTATION METRICS")
    print(
        f"{'Condition':<20} {'Citations':>10} {'Cite P':>10} "
        f"{'Span R':>10} {'NLI labels':>12} {'Unsupported':>12} "
        f"{'Unverifiable':>13} {'Op. rate':>10}"
    )
    print("-" * 108)

    for row in verification_rows:
        print(
            f"{row['condition']:<20} "
            f"{format_count(row['generated_citations']):>10} "
            f"{format_metric(row['citation_precision_chunk_overlap']):>10} "
            f"{format_metric(row['citation_recall_answer_span']):>10} "
            f"{format_count(row['nli_labels_generated']):>12} "
            f"{format_count(row['unsupported_claims']):>12} "
            f"{format_count(row['unverifiable_claims']):>13} "
            f"{format_metric(row['operational_hallucination_rate']):>10}"
        )

    print()
    print("Statistical significance tests are not included in this matrix.")
    print("Verifier labels are automated and not human-rated.")
    print(f"CSV output: {OUTPUT_CSV}")
    print("COMPREHENSIVE ABLATION MATRIX: PASS")


if __name__ == "__main__":
    main()