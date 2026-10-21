from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import PercentFormatter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
PUBLICATION_DIR = OUTPUT_DIR / "phase17_publication_figures"

RETRIEVAL_INPUT = OUTPUT_DIR / "phase14_task1_retrieval_metrics.csv"
EVALUATION_INPUT = OUTPUT_DIR / "phase14_task5_automated_evaluation.json"

EXPECTED_QUESTIONS = 924
FIGURE_WIDTH_IN = 174 / 25.4
PNG_DPI = 600

SCOPES = ("global", "scoped")
METHODS = ("BM25", "Dense", "Hybrid RRF", "Cross-Encoder")
RETRIEVAL_METRICS = ("Recall@5", "Recall@10", "MRR")

METHOD_COLORS = {
    "BM25": "#4E79A7",
    "Dense": "#F28E2B",
    "Hybrid RRF": "#59A14F",
    "Cross-Encoder": "#E15759",
}
METHOD_HATCHES = {
    "BM25": "///",
    "Dense": "\\\\\\",
    "Hybrid RRF": "xxx",
    "Cross-Encoder": "...",
}

CONDITIONS = (
    ("zero_shot", "Zero-shot", "#9C9C9C", None),
    ("dense_rag", "Dense RAG", "#F28E2B", "///"),
    ("bm25_rag", "BM25 RAG", "#4E79A7", "\\\\\\"),
    ("eglr_hv", "EGLR-HV", "#59A14F", "xxx"),
)


def select_sans_serif_font() -> str:
    """Use one of the journal's recommended sans-serif fonts."""
    for family in ("Arial", "Helvetica"):
        try:
            font_manager.findfont(
                FontProperties(family=family),
                fallback_to_default=False,
            )
            return family
        except ValueError:
            continue

    raise RuntimeError(
        "Neither Arial nor Helvetica is available to Matplotlib. "
        "Install one of these fonts, then rerun this script."
    )


def configure_matplotlib() -> str:
    font_family = select_sans_serif_font()

    plt.rcParams.update(
        {
            "font.family": font_family,
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.5,
            "grid.linewidth": 0.4,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )
    return font_family


def load_retrieval_metrics() -> dict[tuple[str, str], dict[str, float]]:
    if not RETRIEVAL_INPUT.exists():
        raise FileNotFoundError(
            f"Required retrieval metrics file not found: {RETRIEVAL_INPUT}"
        )

    with RETRIEVAL_INPUT.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError(f"Retrieval metrics CSV is empty: {RETRIEVAL_INPUT}")

    indexed: dict[tuple[str, str], dict[str, float]] = {}

    for row in rows:
        scope = str(row.get("scope", "")).strip().casefold()
        method = str(row.get("method", "")).strip()

        if scope not in SCOPES:
            raise ValueError(f"Unexpected scope in retrieval CSV: {scope!r}")
        if method not in METHODS:
            raise ValueError(f"Unexpected retrieval method: {method!r}")

        try:
            question_count = int(row["questions_evaluated"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid question count for {scope}/{method}."
            ) from exc

        if question_count != EXPECTED_QUESTIONS:
            raise ValueError(
                f"{scope}/{method} has {question_count} questions; "
                f"expected {EXPECTED_QUESTIONS}."
            )

        key = (scope, method)
        if key in indexed:
            raise ValueError(f"Duplicate retrieval row: {scope}/{method}")

        values: dict[str, float] = {}
        for metric in RETRIEVAL_METRICS:
            try:
                value = float(row[metric])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Missing or invalid {metric} for {scope}/{method}."
                ) from exc

            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"{metric} for {scope}/{method} is outside [0, 1]: {value}"
                )
            values[metric] = value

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
            f"Retrieval CSV combinations do not match expectations. "
            f"Missing: {missing}; extra: {extra}"
        )

    return indexed


def load_evaluation_summary() -> dict[str, dict[str, Any]]:
    if not EVALUATION_INPUT.exists():
        raise FileNotFoundError(
            f"Required evaluation JSON not found: {EVALUATION_INPUT}"
        )

    with EVALUATION_INPUT.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict) or not isinstance(data.get("summary"), dict):
        raise ValueError("Evaluation JSON must contain a summary object.")

    raw_summary = data["summary"]
    validated: dict[str, dict[str, Any]] = {}

    for condition, display_name, _, _ in CONDITIONS:
        row = raw_summary.get(condition)
        if not isinstance(row, dict):
            raise ValueError(f"Missing evaluation summary for {condition}.")

        if row.get("questions_evaluated") != EXPECTED_QUESTIONS:
            raise ValueError(
                f"{display_name} must have {EXPECTED_QUESTIONS} questions; "
                f"found {row.get('questions_evaluated')}."
            )

        try:
            supported = int(row.get("supported_claims") or 0)
            partially_supported = int(row.get("partially_supported_claims") or 0)
            unsupported = int(row.get("unsupported_claims") or 0)
            unverifiable = int(row.get("unverifiable_claims") or 0)
            denominator = int(row.get("hallucination_denominator") or 0)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid claim counts for {display_name}."
            ) from exc

        expected_denominator = supported + partially_supported + unsupported
        if denominator != expected_denominator:
            raise ValueError(
                f"{display_name}: denominator {denominator} does not equal "
                f"supported + partially supported + unsupported "
                f"({expected_denominator})."
            )

        rate_value = row.get("operational_hallucination_rate")

        if condition == "zero_shot":
            if denominator != 0 or rate_value is not None:
                raise ValueError(
                    "Zero-shot should have no evaluable NLI claims and a "
                    "null operational hallucination rate."
                )
            rate = None
        else:
            if denominator <= 0 or rate_value is None:
                raise ValueError(
                    f"{display_name} must have a positive denominator and rate."
                )

            rate = float(rate_value)
            expected_rate = unsupported / denominator
            if not math.isclose(rate, expected_rate, rel_tol=0, abs_tol=1e-9):
                raise ValueError(
                    f"{display_name} rate does not match unsupported / "
                    "hallucination denominator."
                )

        validated[condition] = {
            "questions_evaluated": EXPECTED_QUESTIONS,
            "supported_claims": supported,
            "partially_supported_claims": partially_supported,
            "unsupported_claims": unsupported,
            "unverifiable_claims": unverifiable,
            "hallucination_denominator": denominator,
            "operational_hallucination_rate": rate,
        }

    return validated


def save_formats(figure: Any, stem: str) -> tuple[Path, Path, Path]:
    PUBLICATION_DIR.mkdir(parents=True, exist_ok=True)

    pdf_path = PUBLICATION_DIR / f"{stem}.pdf"
    eps_path = PUBLICATION_DIR / f"{stem}.eps"
    png_path = PUBLICATION_DIR / f"{stem}.png"

    # No tight bounding-box crop: preserve the specified 174 mm canvas width.
    figure.savefig(pdf_path, format="pdf", facecolor="white")
    figure.savefig(eps_path, format="eps", facecolor="white")
    figure.savefig(
        png_path,
        format="png",
        dpi=PNG_DPI,
        facecolor="white",
        transparent=False,
    )

    expected_width_mm = FIGURE_WIDTH_IN * 25.4
    actual_width_mm = figure.get_size_inches()[0] * 25.4
    if not math.isclose(
        actual_width_mm,
        expected_width_mm,
        rel_tol=0,
        abs_tol=0.05,
    ):
        raise RuntimeError(
            f"{stem} canvas width is {actual_width_mm:.2f} mm; "
            f"expected {expected_width_mm:.2f} mm."
        )

    return pdf_path, eps_path, png_path


def eps_dimensions_mm(path: Path) -> tuple[float, float] | None:
    """Read the numeric EPS bounding box for a generated vector file."""
    content = path.read_text(encoding="latin-1", errors="replace")
    boxes: list[tuple[bool, float, float, float, float]] = []

    for line in content.splitlines():
        match = re.match(
            r"^%%(HiResBoundingBox|BoundingBox):\s+"
            r"([-+]?\d+(?:\.\d+)?)\s+"
            r"([-+]?\d+(?:\.\d+)?)\s+"
            r"([-+]?\d+(?:\.\d+)?)\s+"
            r"([-+]?\d+(?:\.\d+)?)\s*$",
            line,
        )
        if match:
            is_hires = match.group(1) == "HiResBoundingBox"
            x1, y1, x2, y2 = map(float, match.groups()[1:])
            boxes.append((is_hires, x1, y1, x2, y2))

    if not boxes:
        return None

    _, x1, y1, x2, y2 = max(boxes, key=lambda item: item[0])
    points_to_mm = 25.4 / 72
    return (x2 - x1) * points_to_mm, (y2 - y1) * points_to_mm


def make_retrieval_figure(
    metrics: dict[tuple[str, str], dict[str, float]],
) -> Any:
    figure, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(FIGURE_WIDTH_IN, 4.2),
        sharey=False,
    )

    metric_positions = np.arange(len(RETRIEVAL_METRICS))
    bar_width = 0.18
    offsets = (
        np.arange(len(METHODS)) - (len(METHODS) - 1) / 2
    ) * bar_width

    for axis, scope, panel_label in zip(
        axes,
        SCOPES,
        ("(a)", "(b)"),
    ):
        all_values: list[float] = []

        for method_index, method in enumerate(METHODS):
            values = [
                metrics[(scope, method)][metric]
                for metric in RETRIEVAL_METRICS
            ]
            all_values.extend(values)

            axis.bar(
                metric_positions + offsets[method_index],
                values,
                width=bar_width,
                color=METHOD_COLORS[method],
                edgecolor="#333333",
                linewidth=0.4,
                hatch=METHOD_HATCHES[method],
                label=method,
            )

        axis.set_xticks(metric_positions)
        axis.set_xticklabels(RETRIEVAL_METRICS)
        axis.set_ylim(0, max(all_values) * 1.22)
        axis.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.45)
        axis.set_axisbelow(True)
        axis.set_ylabel("Score")
        axis.tick_params(axis="both", labelsize=8, width=0.5)

        axis.text(
            0.0,
            1.015,
            panel_label,
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            clip_on=False,
        )

        for spine in axis.spines.values():
            spine.set_linewidth(0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=len(METHODS),
        frameon=False,
        fontsize=8,
        handlelength=1.8,
        columnspacing=1.2,
    )

    figure.subplots_adjust(
        left=0.075,
        right=0.99,
        bottom=0.15,
        top=0.86,
        wspace=0.25,
    )
    return figure


def make_hallucination_figure(
    summary: dict[str, dict[str, Any]],
) -> Any:
    figure, axis = plt.subplots(
        figsize=(FIGURE_WIDTH_IN, 4.0),
    )

    x_positions = np.arange(len(CONDITIONS))
    plot_conditions = [
        condition
        for condition, _, _, _ in CONDITIONS
        if condition != "zero_shot"
    ]

    rates = [
        summary[condition]["operational_hallucination_rate"]
        for condition in plot_conditions
    ]
    colors = [
        color
        for condition, _, color, _ in CONDITIONS
        if condition != "zero_shot"
    ]
    hatches = [
        hatch
        for condition, _, _, hatch in CONDITIONS
        if condition != "zero_shot"
    ]

    bars = axis.bar(
        [1, 2, 3],
        rates,
        width=0.62,
        color=colors,
        edgecolor="#333333",
        linewidth=0.4,
        zorder=3,
    )

    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)

    axis.set_xticks(x_positions)
    axis.set_xticklabels(
        (
            "Zero-shot\n(N/A: no NLI claims)",
            "Dense RAG",
            "BM25 RAG",
            "EGLR-HV",
        )
    )
    axis.set_ylabel("Operational rate")
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    axis.set_ylim(0, max(rates) * 1.42)
    axis.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.45, zorder=0)
    axis.set_axisbelow(True)
    axis.tick_params(axis="both", labelsize=8, width=0.5)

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
            bar.get_height() + max(rates) * 0.025,
            label,
            ha="center",
            va="bottom",
            fontsize=8,
        )

    for spine in axis.spines.values():
        spine.set_linewidth(0.5)

    figure.subplots_adjust(
        left=0.12,
        right=0.99,
        bottom=0.23,
        top=0.94,
    )
    return figure


def main() -> None:
    font_family = configure_matplotlib()
    retrieval_metrics = load_retrieval_metrics()
    evaluation_summary = load_evaluation_summary()

    retrieval_figure = make_retrieval_figure(retrieval_metrics)
    retrieval_paths = save_formats(retrieval_figure, "Fig1")
    retrieval_figure.clear()
    plt.close(retrieval_figure)

    hallucination_figure = make_hallucination_figure(evaluation_summary)
    hallucination_paths = save_formats(hallucination_figure, "Fig2")
    hallucination_figure.clear()
    plt.close(hallucination_figure)

    print("SPRINGER-FORMATTED FIGURES")
    print("---------------------------------------")
    print(f"Sans-serif font: {font_family}")
    print(f"Figure width: {FIGURE_WIDTH_IN * 25.4:.2f} mm")
    print("Maximum journal figure height: 234 mm")
    print(f"PNG raster export: {PNG_DPI} dpi")
    print("Vector font settings: PDF Type 42; PostScript Type 42")
    print("Figure 1 data: global and scoped chunk-level Recall@5, Recall@10, MRR")
    print("Figure 2 data: pooled operational rates from automated NLI labels")
    print("Zero-shot rate: N/A because there are no structured NLI claims")
    print()

    for paths in (retrieval_paths, hallucination_paths):
        eps_path = paths[1]
        dimensions = eps_dimensions_mm(eps_path)
        for path in paths:
            print(f"Output: {path}")

        if dimensions is not None:
            width_mm, height_mm = dimensions
            print(
                f"EPS bounding box: {width_mm:.1f} mm wide x "
                f"{height_mm:.1f} mm high"
            )
            if width_mm > 174.5 or height_mm > 234:
                raise RuntimeError(
                    f"{eps_path.name} exceeds the journal's target "
                    "figure dimensions."
                )
        else:
            print("EPS bounding box: could not be read automatically")

        print()

    print("Figures use hatch patterns as well as color.")
    print("Captions are not embedded; add them in the manuscript.")
    print("No API calls were made.")
    print("PHASE 17 TASK 4: FORMATTING COMPLETE")


if __name__ == "__main__":
    main()