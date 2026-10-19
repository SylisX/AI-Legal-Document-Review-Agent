from __future__ import annotations

import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_CSV = PROJECT_ROOT / "outputs" / "phase14_task1_retrieval_metrics.csv"
OUTPUT_CSV = PROJECT_ROOT / "outputs" / "phase15_task1_retrieval_ablation.csv"

EXPECTED_QUESTIONS = 924
METHODS = ("BM25", "Dense", "Hybrid RRF")
K_VALUES = (1, 5, 10)
METRICS = ("Precision", "Recall", "F1", "SpanRecall", "nDCG")


def main() -> None:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Required Phase 14 metrics file not found: {INPUT_CSV}"
        )

    with INPUT_CSV.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required_columns = {
            "scope",
            "method",
            "questions_evaluated",
            "MRR",
            *{
                f"{metric}@{k}"
                for metric in METRICS
                for k in K_VALUES
            },
        }

        missing_columns = required_columns - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                "Phase 14 metrics CSV is missing required columns: "
                + ", ".join(sorted(missing_columns))
            )

        rows = list(reader)

    selected = {
        row["method"].strip(): row
        for row in rows
        if row["scope"].strip().casefold() == "scoped"
        and row["method"].strip() in METHODS
    }

    missing_methods = set(METHODS) - set(selected)
    if missing_methods:
        raise ValueError(
            "Missing scoped retrieval methods: "
            + ", ".join(sorted(missing_methods))
        )

    output_rows = []
    for method in METHODS:
        source = selected[method]
        question_count = int(source["questions_evaluated"])

        if question_count != EXPECTED_QUESTIONS:
            raise ValueError(
                f"{method} was evaluated on {question_count} questions; "
                f"expected {EXPECTED_QUESTIONS}."
            )

        result = {
            "scope": "scoped",
            "method": method,
            "questions_evaluated": question_count,
        }

        for metric in METRICS:
            for k in K_VALUES:
                column = f"{metric}@{k}"
                result[column] = float(source[column])

        result["MRR"] = float(source["MRR"])
        output_rows.append(result)

    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(output_rows[0].keys()))
        writer.writeheader()
        writer.writerows(output_rows)

    print("RETRIEVAL ABLATION")
    print("Scope: scoped")
    print(f"Questions per method: {EXPECTED_QUESTIONS}")
    print("Methods: BM25, Dense, Hybrid RRF")

    for k in K_VALUES:
        print()
        print(f"METRICS AT @{k}")
        print(
            f"{'Method':<12} {'Precision':>10} {'Recall':>10} "
            f"{'F1':>10} {'SpanRecall':>12} {'nDCG':>10}"
        )
        print("-" * 68)

        for row in output_rows:
            print(
                f"{row['method']:<12} "
                f"{row[f'Precision@{k}']:>10.4f} "
                f"{row[f'Recall@{k}']:>10.4f} "
                f"{row[f'F1@{k}']:>10.4f} "
                f"{row[f'SpanRecall@{k}']:>12.4f} "
                f"{row[f'nDCG@{k}']:>10.4f}"
            )

    print()
    print("MEAN RECIPROCAL RANK")
    for row in output_rows:
        print(f"{row['method']}: {row['MRR']:.4f}")

    print()
    print(f"CSV output: {OUTPUT_CSV}")
    print("PHASE 15 TASK 1: PASS")


if __name__ == "__main__":
    main()