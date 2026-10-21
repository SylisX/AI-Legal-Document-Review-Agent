from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs"

INPUT_PATH = OUTPUT_DIR / "phase14_task5_automated_evaluation.json"
PDF_PATH = OUTPUT_DIR / "phase17_task3_hallucination_rate.pdf"
EPS_PATH = OUTPUT_DIR / "phase17_task3_hallucination_rate.eps"
PNG_PATH = OUTPUT_DIR / "phase17_task3_hallucination_rate.png"

EXPECTED_QUESTIONS = 924

CONDITIONS = (
    ("zero_shot", "Zero-shot", "#9C9C9C"),
    ("dense_rag", "Dense RAG", "#F28E2B"),
    ("bm25_rag", "BM25 RAG", "#4E79A7"),
    ("eglr_hv", "EGLR-HV", "#59A14F"),
)


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required evaluation file not found: {path}")

    with path.open("r", encoding="utf-8") as input_file:
        data = json.load(input_file)

    if not isinstance(data, dict):
        raise ValueError("Evaluation JSON root must be an object.")
    return data


def validate_summary(
    data: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    summary = data.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("Evaluation JSON has no condition summary.")

    validated: dict[str, dict[str, Any]] = {}

    for condition, display_name, _ in CONDITIONS:
        row = summary.get(condition)
        if not isinstance(row, dict):
            raise ValueError(f"Missing summary for condition: {condition}")

        if row.get("questions_evaluated") != EXPECTED_QUESTIONS:
            raise ValueError(
                f"{display_name} must contain {EXPECTED_QUESTIONS} questions; "
                f"found {row.get('questions_evaluated')}."
            )

        denominator = int(row.get("hallucination_denominator") or 0)
        unsupported = int(row.get("unsupported_claims") or 0)
        supported = int(row.get("supported_claims") or 0)
        partially_supported = int(row.get("partially_supported_claims") or 0)
        rate = row.get("operational_hallucination_rate")

        expected_denominator = (
            supported + partially_supported + unsupported
        )
        if denominator != expected_denominator:
            raise ValueError(
                f"{display_name} denominator ({denominator}) does not match "
                "supported + partially supported + unsupported claim counts "
                f"({expected_denominator})."
            )

        if condition == "zero_shot":
            if denominator != 0 or rate is not None:
                raise ValueError(
                    "Zero-shot should have no evaluable NLI claims and an "
                    "N/A operational rate."
                )
        else:
            if denominator <= 0:
                raise ValueError(
                    f"{display_name} has no evaluable NLI claims."
                )
            if rate is None:
                raise ValueError(
                    f"{display_name} is missing its operational rate."
                )

            rate = float(rate)
            expected_rate = unsupported / denominator
            if abs(rate - expected_rate) > 1e-9:
                raise ValueError(
                    f"{display_name} rate does not match unsupported / "
                    "hallucination denominator."
                )

        validated[condition] = {
            "display_name": display_name,
            "questions_evaluated": EXPECTED_QUESTIONS,
            "unsupported_claims": unsupported,
            "supported_claims": supported,
            "partially_supported_claims": partially_supported,
            "unverifiable_claims": int(row.get("unverifiable_claims") or 0),
            "hallucination_denominator": denominator,
            "operational_hallucination_rate": (
                None if rate is None else float(rate)
            ),
        }

    return validated


def main() -> None:
    data = load_json(INPUT_PATH)
    summary = validate_summary(data)

    plot_conditions = [
        condition
        for condition, _, _ in CONDITIONS
        if condition != "zero_shot"
    ]
    x_positions = list(range(len(CONDITIONS)))
    rates = [
        summary[condition]["operational_hallucination_rate"]
        for condition in plot_conditions
    ]
    colors = [
        color
        for condition, _, color in CONDITIONS
        if condition != "zero_shot"
    ]

    figure, axis = plt.subplots(figsize=(9.5, 5.8))
    bars = axis.bar(
        [x_positions[index] for index in range(1, len(CONDITIONS))],
        rates,
        color=colors,
        width=0.62,
        edgecolor="white",
        linewidth=0.7,
    )

    axis.set_title(
        "Operational Hallucination Rate Across Configurations",
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    axis.set_ylabel("Operational rate (lower is better)")
    axis.set_xticks(x_positions)
    axis.set_xticklabels(
    [
        "Zero-shot\n(N/A: no NLI claims)",
        "Dense RAG",
        "BM25 RAG",
        "EGLR-HV",
    ]
    )
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    axis.set_ylim(0, max(rates) * 1.55)
    axis.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.45)
    axis.set_axisbelow(True)


    for bar, condition in zip(bars, plot_conditions):
        row = summary[condition]
        rate = row["operational_hallucination_rate"]
        label = (
            f"{rate:.2%}\n"
            f"{row['unsupported_claims']:,}/"
            f"{row['hallucination_denominator']:,} claims"
        )
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(rates) * 0.035,
            label,
            ha="center",
            va="bottom",
            fontsize=9,
        )

    figure.text(
        0.5,
        0.02,
        (
            "Rate = unsupported / (supported + partially supported + "
            "unsupported); unverifiable claims excluded. "
            "Automated NLI proxy, not human-rated legal correctness."
        ),
        ha="center",
        va="bottom",
        fontsize=8,
        color="#555555",
        wrap=True,
    )
    figure.tight_layout(rect=(0.03, 0.09, 0.98, 0.98))

    figure.savefig(PDF_PATH, bbox_inches="tight")
    figure.savefig(EPS_PATH, format="eps", dpi=300, bbox_inches="tight")
    figure.savefig(PNG_PATH, dpi=300, bbox_inches="tight")
    plt.close(figure)

    print("OPERATIONAL HALLUCINATION RATE BY CONFIGURATION")
    print("---------------------------------------")
    print(f"Questions per configuration: {EXPECTED_QUESTIONS}")
    print(
        "Rate definition: unsupported / "
        "(supported + partially supported + unsupported)"
    )
    print("Unverifiable claims are excluded from the denominator.")
    print("The rate is an automated NLI proxy, not human-rated legal correctness.")
    print()
    print(
        f"{'Configuration':<16} {'Unsupported':>12} "
        f"{'Denominator':>12} {'Rate':>10}"
    )
    print("-" * 55)

    for condition, display_name, _ in CONDITIONS:
        row = summary[condition]
        rate = row["operational_hallucination_rate"]

        if rate is None:
            print(
                f"{display_name:<16} {'N/A':>12} "
                f"{row['hallucination_denominator']:>12} {'N/A':>10}"
            )
        else:
            print(
                f"{display_name:<16} "
                f"{row['unsupported_claims']:>12} "
                f"{row['hallucination_denominator']:>12,} "
                f"{rate:>9.2%}"
            )

    print()
    print(f"PDF output: {PDF_PATH}")
    print(f"EPS output: {EPS_PATH}")
    print(f"PNG output: {PNG_PATH}")
    print("No API calls were made.")
    print("PHASE 17 TASK 3: PASS")


if __name__ == "__main__":
    main()