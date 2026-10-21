from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs"

INPUT_PATH = OUTPUT_DIR / "phase14_task1_retrieval_metrics.csv"
PDF_PATH = OUTPUT_DIR / "phase17_task2_retrieval_comparison.pdf"
EPS_PATH = OUTPUT_DIR / "phase17_task2_retrieval_comparison.eps"
PNG_PATH = OUTPUT_DIR / "phase17_task2_retrieval_comparison.png"

EXPECTED_QUESTIONS = 924
SCOPES = ("global", "scoped")
METHODS = ("BM25", "Dense", "Hybrid RRF", "Cross-Encoder")
METRICS = (
    ("Recall@5", "Recall@5"),
    ("Recall@10", "Recall@10"),
    ("MRR", "MRR"),
)

COLORS = {
    "BM25": "#4E79A7",
    "Dense": "#F28E2B",
    "Hybrid RRF": "#59A14F",
    "Cross-Encoder": "#E15759",
}


def load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Required retrieval metrics file not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as input_file:
        rows = list(csv.DictReader(input_file))

    if not rows:
        raise ValueError(f"Retrieval metrics CSV is empty: {path}")
    return rows


def validate_and_index(
    rows: list[dict[str, Any]],
) -> dict[tuple[str, str], dict[str, float]]:
    indexed: dict[tuple[str, str], dict[str, float]] = {}

    for row in rows:
        scope = str(row.get("scope", "")).strip().casefold()
        method = str(row.get("method", "")).strip()

        if scope not in SCOPES:
            raise ValueError(f"Unexpected scope in metrics CSV: {scope}")
        if method not in METHODS:
            raise ValueError(f"Unexpected retrieval method: {method}")

        try:
            question_count = int(row["questions_evaluated"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid questions_evaluated value for {scope}/{method}."
            ) from exc

        if question_count != EXPECTED_QUESTIONS:
            raise ValueError(
                f"{scope}/{method} has {question_count} questions; "
                f"expected {EXPECTED_QUESTIONS}."
            )

        key = (scope, method)
        if key in indexed:
            raise ValueError(f"Duplicate metrics row for {scope}/{method}.")

        values: dict[str, float] = {}
        for csv_column, display_name in METRICS:
            try:
                value = float(row[csv_column])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Missing or invalid {csv_column} for {scope}/{method}."
                ) from exc

            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"{csv_column} outside [0, 1] for {scope}/{method}: {value}"
                )
            values[display_name] = value

        indexed[key] = values

    expected_keys = {
        (scope, method)
        for scope in SCOPES
        for method in METHODS
    }
    if set(indexed) != expected_keys:
        missing = sorted(expected_keys - set(indexed))
        extra = sorted(set(indexed) - expected_keys)
        raise ValueError(
            f"Metrics rows do not match expected scope/method combinations. "
            f"Missing: {missing}; extra: {extra}"
        )

    return indexed


def main() -> None:
    rows = load_rows(INPUT_PATH)
    metrics = validate_and_index(rows)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    figure, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(12.0, 5.2),
        sharey=False,
    )

    metric_labels = [display_name for _, display_name in METRICS]
    x_positions = np.arange(len(metric_labels))
    bar_width = 0.18
    offsets = (
        np.arange(len(METHODS)) - (len(METHODS) - 1) / 2
    ) * bar_width

    for axis, scope in zip(axes, SCOPES):
        all_values: list[float] = []

        for method_index, method in enumerate(METHODS):
            values = [
                metrics[(scope, method)][metric]
                for metric in metric_labels
            ]
            all_values.extend(values)

            axis.bar(
                x_positions + offsets[method_index],
                values,
                width=bar_width,
                color=COLORS[method],
                label=method,
                edgecolor="white",
                linewidth=0.5,
            )

        axis.set_title(f"{scope.title()} retrieval")
        axis.set_xticks(x_positions)
        axis.set_xticklabels(metric_labels)
        axis.set_ylabel("Score")
        axis.set_ylim(0, max(all_values) * 1.2)
        axis.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.45)
        axis.set_axisbelow(True)

        # Make the independent y-axis range explicit for this panel.
        axis.text(
            0.98,
            0.97,
            f"Y-axis: 0–{axis.get_ylim()[1]:.2f}",
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            color="#555555",
        )

    figure.suptitle(
        "Retrieval Comparison: Recall@5, Recall@10, and MRR",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    figure.legend(
        METHODS,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=len(METHODS),
        frameon=False,
    )
    figure.text(
        0.5,
        0.025,
        (
            "Each scope contains 924 questions. Panels use separate y-axis "
            "ranges; compare methods within each scope."
        ),
        ha="center",
        va="bottom",
        fontsize=8,
        color="#555555",
    )
    figure.tight_layout(rect=(0.03, 0.08, 0.98, 0.84))

    figure.savefig(PDF_PATH, bbox_inches="tight")
    figure.savefig(EPS_PATH, format="eps", dpi=300, bbox_inches="tight")
    figure.savefig(PNG_PATH, dpi=300, bbox_inches="tight")
    plt.close(figure)

    print("RETRIEVAL COMPARISON FIGURE")
    print("---------------------------------------")
    print(f"Input rows validated: {len(rows)}")
    print(f"Questions per scope/method: {EXPECTED_QUESTIONS}")
    print("Scopes: Global, Scoped")
    print("Methods: BM25, Dense, Hybrid RRF, Cross-Encoder")
    print("Metrics: chunk-level Recall@5, chunk-level Recall@10, MRR")
    print("Panel y-axis ranges differ; comparisons are within each scope.")
    print()
    print(f"{'Scope':<10} {'Method':<16} {'Recall@5':>10} {'Recall@10':>11} {'MRR':>9}")
    print("-" * 62)

    for scope in SCOPES:
        for method in METHODS:
            values = metrics[(scope, method)]
            print(
                f"{scope:<10} {method:<16} "
                f"{values['Recall@5']:>10.4f} "
                f"{values['Recall@10']:>11.4f} "
                f"{values['MRR']:>9.4f}"
            )

    print()
    print(f"PDF output: {PDF_PATH}")
    print(f"EPS output: {EPS_PATH}")
    print(f"PNG output: {PNG_PATH}")
    print("No API calls were made.")
    print("PHASE 17 TASK 2: PASS")


if __name__ == "__main__":
    main()