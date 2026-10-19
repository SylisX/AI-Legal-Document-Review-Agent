from __future__ import annotations

import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_CSV = PROJECT_ROOT / "outputs" / "phase14_task1_retrieval_metrics.csv"
OUTPUT_CSV = PROJECT_ROOT / "outputs" / "phase15_task2_reranking_ablation.csv"

EXPECTED_QUESTIONS = 924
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

    scoped = {
        row["method"].strip(): row
        for row in rows
        if row["scope"].strip().casefold() == "scoped"
    }

    required_methods = ("Hybrid RRF", "Cross-Encoder")
    missing_methods = set(required_methods) - set(scoped)
    if missing_methods:
        raise ValueError(
            "Missing scoped methods: " + ", ".join(sorted(missing_methods))
        )

    for method in required_methods:
        count = int(scoped[method]["questions_evaluated"])
        if count != EXPECTED_QUESTIONS:
            raise ValueError(
                f"{method} was evaluated on {count} questions; "
                f"expected {EXPECTED_QUESTIONS}."
            )

    without = scoped["Hybrid RRF"]
    with_reranker = scoped["Cross-Encoder"]

    output_rows = [
        {
            "scope": "scoped",
            "condition": "Hybrid RRF without Cross-Encoder",
            "questions_evaluated": EXPECTED_QUESTIONS,
            **{
                f"{metric}@{k}": float(without[f"{metric}@{k}"])
                for metric in METRICS
                for k in K_VALUES
            },
            "MRR": float(without["MRR"]),
        },
        {
            "scope": "scoped",
            "condition": "Hybrid RRF with Cross-Encoder",
            "questions_evaluated": EXPECTED_QUESTIONS,
            **{
                f"{metric}@{k}": float(with_reranker[f"{metric}@{k}"])
                for metric in METRICS
                for k in K_VALUES
            },
            "MRR": float(with_reranker["MRR"]),
        },
        {
            "scope": "scoped",
            "condition": "Change (with minus without)",
            "questions_evaluated": EXPECTED_QUESTIONS,
            **{
                f"{metric}@{k}": (
                    float(with_reranker[f"{metric}@{k}"])
                    - float(without[f"{metric}@{k}"])
                )
                for metric in METRICS
                for k in K_VALUES
            },
            "MRR": float(with_reranker["MRR"]) - float(without["MRR"]),
        },
    ]

    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(output_rows[0].keys()))
        writer.writeheader()
        writer.writerows(output_rows)

    print("RERANKING ABLATION")
    print("Scope: scoped")
    print(f"Questions per condition: {EXPECTED_QUESTIONS}")
    print("Without: Hybrid RRF ranking")
    print("With: same Hybrid RRF candidates reranked by Cross-Encoder")

    for k in K_VALUES:
        print()
        print(f"METRICS AT @{k}")
        print(
            f"{'Condition':<42} {'Precision':>10} {'Recall':>10} "
            f"{'F1':>10} {'SpanRecall':>12} {'nDCG':>10}"
        )
        print("-" * 98)

        for row in output_rows:
            print(
                f"{row['condition']:<42} "
                f"{row[f'Precision@{k}']:>10.4f} "
                f"{row[f'Recall@{k}']:>10.4f} "
                f"{row[f'F1@{k}']:>10.4f} "
                f"{row[f'SpanRecall@{k}']:>12.4f} "
                f"{row[f'nDCG@{k}']:>10.4f}"
            )

    print()
    print("MEAN RECIPROCAL RANK")
    for row in output_rows:
        print(f"{row['condition']}: {row['MRR']:.4f}")

    print()
    print(f"CSV output: {OUTPUT_CSV}")
    print("PHASE 15 TASK 2: PASS")


if __name__ == "__main__":
    main()