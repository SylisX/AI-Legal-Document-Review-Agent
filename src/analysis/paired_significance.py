from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t as student_t
from scipy.stats import ttest_rel, wilcoxon


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs"

INPUT_PATH = OUTPUT_DIR / "phase14_task5_automated_evaluation.json"
OUTPUT_CSV_PATH = OUTPUT_DIR / "phase17_task1_significance.csv"
OUTPUT_JSON_PATH = OUTPUT_DIR / "phase17_task1_significance.json"

EXPECTED_QUESTIONS = 924
EXPECTED_CONTRACTS = 77
ALPHA = 0.01
CONFIDENCE_LEVEL = 0.95

CONDITIONS = ("dense_rag", "bm25_rag", "eglr_hv")
METRICS = (
    "citation_precision_chunk_overlap",
    "citation_recall_answer_span",
    "operational_hallucination_rate",
)
COMPARISONS = (
    ("dense_rag", "eglr_hv", "EGLR-HV vs Dense RAG"),
    ("bm25_rag", "eglr_hv", "EGLR-HV vs BM25 RAG"),
)


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Required input file not found: {path}")
    with path.open("r", encoding="utf-8") as input_file:
        return json.load(input_file)


def metric_value(value: Any) -> float | None:
    if value is None or value == "":
        return None

    result = float(value)
    if not np.isfinite(result):
        return None
    return result


def holm_adjust(p_values: list[float]) -> list[float]:
    """Return Holm-adjusted p-values in their original order."""
    number_of_tests = len(p_values)
    order = sorted(range(number_of_tests), key=lambda index: p_values[index])

    adjusted = [1.0] * number_of_tests
    running_max = 0.0

    for rank, index in enumerate(order):
        candidate = min(
            1.0,
            (number_of_tests - rank) * p_values[index],
        )
        running_max = max(running_max, candidate)
        adjusted[index] = running_max

    return adjusted


def load_paired_data() -> tuple[
    dict[str, dict[str, dict[str, float | None]]],
    dict[str, str],
]:
    data = load_json(INPUT_PATH)
    rows = data.get("per_question")

    if not isinstance(rows, list):
        raise ValueError("Evaluation JSON has no per_question list.")

    scores: dict[str, dict[str, dict[str, float | None]]] = {
        condition: {metric: {} for metric in METRICS}
        for condition in CONDITIONS
    }
    question_to_contract: dict[str, str] = {}
    seen: dict[str, set[str]] = {
        condition: set() for condition in CONDITIONS
    }

    for row in rows:
        condition = str(row.get("condition", ""))
        if condition not in CONDITIONS:
            continue

        question_id = str(row.get("question_id", ""))
        document_id = str(row.get("document_id", ""))

        if not question_id or not document_id:
            raise ValueError(
                f"Missing question_id or document_id in {condition} row."
            )
        if row.get("generation_status") != "success":
            raise ValueError(
                f"Generation status is not success for "
                f"{condition}, {question_id}."
            )
        if question_id in seen[condition]:
            raise ValueError(
                f"Duplicate question in {condition}: {question_id}"
            )

        seen[condition].add(question_id)

        previous_document = question_to_contract.setdefault(
            question_id, document_id
        )
        if previous_document != document_id:
            raise ValueError(
                f"Question {question_id} maps to multiple contracts."
            )

        for metric in METRICS:
            value = metric_value(row.get(metric))
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"Metric {metric} outside [0, 1] for "
                    f"{condition}, {question_id}: {value}"
                )
            scores[condition][metric][question_id] = value

    expected_ids = set(question_to_contract)
    if len(expected_ids) != EXPECTED_QUESTIONS:
        raise ValueError(
            f"Expected {EXPECTED_QUESTIONS} unique questions; "
            f"found {len(expected_ids)}."
        )

    for condition in CONDITIONS:
        if seen[condition] != expected_ids:
            raise ValueError(
                f"{condition} does not contain the same "
                f"{EXPECTED_QUESTIONS} questions."
            )

    contract_count = len(set(question_to_contract.values()))
    if contract_count != EXPECTED_CONTRACTS:
        raise ValueError(
            f"Expected {EXPECTED_CONTRACTS} contracts; "
            f"found {contract_count}."
        )

    return scores, question_to_contract


def compare_conditions(
    *,
    baseline: str,
    eglr: str,
    comparison_name: str,
    metric: str,
    scores: dict[str, dict[str, dict[str, float | None]]],
    question_to_contract: dict[str, str],
) -> dict[str, Any]:
    baseline_scores = scores[baseline][metric]
    eglr_scores = scores[eglr][metric]

    paired_questions = sorted(
        question_id
        for question_id in baseline_scores.keys() & eglr_scores.keys()
        if baseline_scores[question_id] is not None
        and eglr_scores[question_id] is not None
    )
    if not paired_questions:
        raise ValueError(f"No paired values for {comparison_name}, {metric}.")

    baseline_by_contract: dict[str, list[float]] = {}
    eglr_by_contract: dict[str, list[float]] = {}

    for question_id in paired_questions:
        document_id = question_to_contract[question_id]
        baseline_by_contract.setdefault(document_id, []).append(
            float(baseline_scores[question_id])
        )
        eglr_by_contract.setdefault(document_id, []).append(
            float(eglr_scores[question_id])
        )

    paired_contracts = sorted(
        baseline_by_contract.keys() & eglr_by_contract.keys()
    )
    if len(paired_contracts) < 2:
        raise ValueError(
            f"Too few paired contracts for {comparison_name}, {metric}."
        )

    baseline_means = np.asarray(
        [
            np.mean(baseline_by_contract[contract_id])
            for contract_id in paired_contracts
        ],
        dtype=float,
    )
    eglr_means = np.asarray(
        [
            np.mean(eglr_by_contract[contract_id])
            for contract_id in paired_contracts
        ],
        dtype=float,
    )
    differences = eglr_means - baseline_means
    pair_count = len(differences)

    # Primary analysis: paired t-test of the mean contract-level difference.
    t_result = ttest_rel(
        eglr_means,
        baseline_means,
        alternative="two-sided",
    )
    t_statistic = float(t_result.statistic)
    t_p_value = float(t_result.pvalue)

    mean_difference = float(np.mean(differences))
    standard_error = float(np.std(differences, ddof=1) / np.sqrt(pair_count))
    t_critical = float(
        student_t.ppf(
            1 - (1 - CONFIDENCE_LEVEL) / 2,
            df=pair_count - 1,
        )
    )
    t_ci_low = mean_difference - t_critical * standard_error
    t_ci_high = mean_difference + t_critical * standard_error

    # Sensitivity analysis: Wilcoxon signed-rank test on the same paired
    # contract-level averages. Its p-value is not used for the primary
    # significance decision.
    if np.allclose(differences, 0.0):
        wilcoxon_statistic = 0.0
        wilcoxon_p_value = 1.0
    else:
        wilcoxon_result = wilcoxon(
            differences,
            zero_method="wilcox",
            alternative="two-sided",
            method="auto",
        )
        wilcoxon_statistic = float(wilcoxon_result.statistic)
        wilcoxon_p_value = float(wilcoxon_result.pvalue)

    return {
        "comparison": comparison_name,
        "metric": metric,
        "baseline_condition": baseline,
        "eglr_condition": eglr,
        "paired_questions": len(paired_questions),
        "paired_contracts": pair_count,
        "baseline_mean_equal_contract_weight": float(baseline_means.mean()),
        "eglr_mean_equal_contract_weight": float(eglr_means.mean()),
        "mean_delta_eglr_minus_baseline": mean_difference,
        "median_delta_eglr_minus_baseline": float(np.median(differences)),
        "paired_t_statistic": t_statistic,
        "paired_t_p_value": t_p_value,
        "paired_t_95_ci_low": float(t_ci_low),
        "paired_t_95_ci_high": float(t_ci_high),
        "paired_t_holm_adjusted_p": None,
        "significant_primary_at_alpha_0_01": None,
        "wilcoxon_statistic": wilcoxon_statistic,
        "wilcoxon_p_value_sensitivity": wilcoxon_p_value,
        "wilcoxon_holm_adjusted_p_sensitivity": None,
    }


def main() -> None:
    scores, question_to_contract = load_paired_data()

    results: list[dict[str, Any]] = []
    for baseline, eglr, comparison_name in COMPARISONS:
        for metric in METRICS:
            results.append(
                compare_conditions(
                    baseline=baseline,
                    eglr=eglr,
                    comparison_name=comparison_name,
                    metric=metric,
                    scores=scores,
                    question_to_contract=question_to_contract,
                )
            )

    # The paired t-test is the primary inferential analysis. Holm correction
    # is applied across its six baseline-versus-EGLR-HV comparisons.
    primary_adjusted = holm_adjust(
        [row["paired_t_p_value"] for row in results]
    )
    for row, adjusted_p in zip(results, primary_adjusted):
        row["paired_t_holm_adjusted_p"] = adjusted_p
        row["significant_primary_at_alpha_0_01"] = adjusted_p < ALPHA

    # Wilcoxon results are a sensitivity check, adjusted separately across
    # the same six comparisons. They do not determine the primary conclusion.
    sensitivity_adjusted = holm_adjust(
        [row["wilcoxon_p_value_sensitivity"] for row in results]
    )
    for row, adjusted_p in zip(results, sensitivity_adjusted):
        row["wilcoxon_holm_adjusted_p_sensitivity"] = adjusted_p

    report = {
        "phase": 17,
        "task": 1,
        "status": "complete",
        "analysis": (
            "paired baseline versus EGLR-HV tests with a primary paired "
            "t-test and Wilcoxon sensitivity analysis"
        ),
        "input": str(INPUT_PATH),
        "questions_in_benchmark": EXPECTED_QUESTIONS,
        "contracts_in_benchmark": EXPECTED_CONTRACTS,
        "unit_of_analysis": (
            "Question-level values are averaged within each contract; "
            "the 77 paired contract averages are the test observations."
        ),
        "primary_test": (
            "Two-sided paired t-test on contract-level averages. The reported "
            "mean delta and t-based confidence interval use the same mean "
            "difference estimand."
        ),
        "sensitivity_test": (
            "Two-sided Wilcoxon signed-rank test on the same paired "
            "contract-level averages. Its Holm-adjusted p-values are "
            "reported as sensitivity results."
        ),
        "multiple_comparison_correction": (
            "Holm correction across six primary paired t-tests; separately "
            "across the six Wilcoxon sensitivity tests."
        ),
        "primary_significance_threshold": ALPHA,
        "confidence_interval": (
            "Two-sided 95% paired t confidence interval for the mean "
            "contract-level difference."
        ),
        "limitations": [
            "The analysis is post hoc and was not preregistered.",
            (
                "Operational hallucination rate uses automated NLI labels; "
                "it is not human-rated legal correctness."
            ),
            (
                "Wilcoxon sensitivity results do not replace the primary "
                "paired t-test conclusion."
            ),
        ],
        "results": results,
        "api_calls_made": False,
    }

    OUTPUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    with OUTPUT_CSV_PATH.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as output_file:
        fields = list(results[0].keys())
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    print("PAIRED BASELINE VS EGLR-HV SIGNIFICANCE ANALYSIS")
    print("Questions: 924; contracts: 77")
    print("Unit: contract-level paired averages")
    print("Primary test: paired t-test")
    print("Sensitivity test: paired Wilcoxon signed-rank test")
    print("Holm correction: six comparisons per test method")
    print(f"Primary significance threshold: adjusted p < {ALPHA}")
    print("95% paired t confidence intervals for mean differences")
    print()
    print(
        f"{'Comparison':28} {'Metric':38} {'Q':>4} {'Contracts':>9} "
        f"{'Mean Δ':>9} {'95% CI':>21} {'t p':>9} {'t Holm p':>10} "
        f"{'t p<.01':>8} {'Wilcoxon p':>11} {'Wilcox Holm':>12}"
    )
    print("-" * 180)

    for row in results:
        interval = (
            f"[{row['paired_t_95_ci_low']:.4f}, "
            f"{row['paired_t_95_ci_high']:.4f}]"
        )
        print(
            f"{row['comparison']:<28} "
            f"{row['metric']:<38} "
            f"{row['paired_questions']:>4} "
            f"{row['paired_contracts']:>9} "
            f"{row['mean_delta_eglr_minus_baseline']:>9.4f} "
            f"{interval:>21} "
            f"{row['paired_t_p_value']:>9.4g} "
            f"{row['paired_t_holm_adjusted_p']:>10.4g} "
            f"{str(row['significant_primary_at_alpha_0_01']):>8} "
            f"{row['wilcoxon_p_value_sensitivity']:>11.4g} "
            f"{row['wilcoxon_holm_adjusted_p_sensitivity']:>12.4g}"
        )

    print()
    print(
        "Operational hallucination rate is an automated NLI measure, "
        "not human-rated legal correctness."
    )
    print("No API calls were made.")
    print(f"CSV output: {OUTPUT_CSV_PATH}")
    print(f"JSON output: {OUTPUT_JSON_PATH}")
    print("PHASE 17 TASK 1: PASS")


if __name__ == "__main__":
    main()