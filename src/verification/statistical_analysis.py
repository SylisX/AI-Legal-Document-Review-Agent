from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.reranking.metrics import (
    build_source_paragraph_index,
    evaluate_query,
    load_json,
    ordered_candidates,
    rows_by_question_id,
    validate_gold_answer,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs"

PER_QUERY_PATH = (
    OUTPUT_DIR
    / "phase11_task4_scope_experiment"
    / "per_query_results.json"
)
SCOPED_RERANK_PATH = (
    OUTPUT_DIR
    / "phase11_task4_scope_experiment"
    / "scoped_reranked_full.json"
)
CORPUS_PATH = OUTPUT_DIR / "bm25_benchmark_corpus.json"
SCHEMA_PATH = OUTPUT_DIR / "benchmark_schema.json"
PARSED_PATH = OUTPUT_DIR / "cuad_parsed.json"
GENERATION_EVAL_PATH = (
    OUTPUT_DIR / "phase14_task5_automated_evaluation.json"
)

OUTPUT_CSV_PATH = OUTPUT_DIR / "phase15_statistical_analysis.csv"
OUTPUT_JSON_PATH = OUTPUT_DIR / "phase15_statistical_analysis.json"

EXPECTED_QUESTIONS = 924
EXPECTED_CONTRACTS = 77
BOOTSTRAP_REPLICATES = 20_000
SIGN_FLIP_REPLICATES = 100_000
RANDOM_SEED = 20261019
SIGN_FLIP_BATCH_SIZE = 5_000

RETRIEVAL_METRICS = ("SpanRecall@5", "nDCG@10", "MRR")
ANSWER_METRICS = (
    "citation_precision_chunk_overlap",
    "citation_recall_answer_span",
    "operational_hallucination_rate",
)


def validate_rows(
    rows: list[dict[str, Any]],
    source: str,
) -> dict[str, dict[str, Any]]:
    indexed = rows_by_question_id(rows, source)
    if len(indexed) != EXPECTED_QUESTIONS:
        raise ValueError(
            f"{source} must contain {EXPECTED_QUESTIONS} questions; "
            f"found {len(indexed)}."
        )
    return indexed


def build_retrieval_scores() -> tuple[
    dict[str, dict[str, dict[str, float]]],
    dict[str, str],
]:
    per_query_rows = load_json(PER_QUERY_PATH)
    rerank_data = load_json(SCOPED_RERANK_PATH)
    corpus_data = load_json(CORPUS_PATH)
    schema_data = load_json(SCHEMA_PATH)
    parsed_data = load_json(PARSED_PATH)

    if not isinstance(per_query_rows, list):
        raise ValueError("Phase 11 retrieval data must be a JSON list.")

    rerank_rows = rerank_data.get("results")
    if not isinstance(rerank_rows, list):
        raise ValueError("Scoped reranking output has no results list.")

    query_by_id = validate_rows(per_query_rows, "Phase 11 retrieval data")
    rerank_by_id = validate_rows(rerank_rows, "Scoped reranking data")

    if set(query_by_id) != set(rerank_by_id):
        raise ValueError(
            "Retrieval and reranking outputs do not use the same questions."
        )

    chunks = corpus_data.get("chunks")
    if not isinstance(chunks, list):
        raise ValueError("Benchmark corpus has no chunks list.")

    expected_ids = set(query_by_id)
    source_paragraphs = build_source_paragraph_index(parsed_data)

    answers_by_question: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for answer in schema_data.get("ground_truth_answers", []):
        if answer.get("answer_status") != "valid":
            continue

        question_id = str(answer.get("question_id"))
        if question_id in expected_ids:
            validate_gold_answer(answer, source_paragraphs)
            answers_by_question[question_id].append(answer)

    chunk_index: dict[str, dict[str, Any]] = {}
    chunks_by_document: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for chunk in chunks:
        chunk_id = str(chunk.get("chunk_id", ""))
        document_id = str(chunk.get("document_id", ""))

        if not chunk_id or not document_id:
            raise ValueError("A corpus chunk is missing an ID.")
        if chunk_id in chunk_index:
            raise ValueError(f"Duplicate corpus chunk ID: {chunk_id}")

        chunk_index[chunk_id] = chunk
        chunks_by_document[document_id].append(chunk)

    method_specs = (
        ("BM25", "scoped_bm25"),
        ("Dense", "scoped_dense"),
        ("Hybrid RRF", "scoped_hybrid"),
    )
    method_names = (
        "BM25",
        "Dense",
        "Hybrid RRF",
        "Cross-Encoder",
    )
    scores: dict[str, dict[str, dict[str, float]]] = {
        method: {metric: {} for metric in RETRIEVAL_METRICS}
        for method in method_names
    }
    document_by_question: dict[str, str] = {}

    for question_id, row in query_by_id.items():
        document_id = str(row["document_id"])
        document_by_question[question_id] = document_id
        answers = answers_by_question.get(question_id, [])

        if not answers:
            raise ValueError(
                f"No valid gold answer for question {question_id}."
            )

        methods = row.get("methods", {})

        for method_name, method_key in method_specs:
            candidates = ordered_candidates(
                methods[method_key]["top_50"],
                "rank",
            )
            metric_row = evaluate_query(
                candidates=candidates,
                answers=answers,
                target_document_id=document_id,
                chunk_index=chunk_index,
                chunks_by_document=chunks_by_document,
                source_paragraphs=source_paragraphs,
            )
            for metric in RETRIEVAL_METRICS:
                scores[method_name][metric][question_id] = float(
                    metric_row[metric]
                )

        rerank_row = rerank_by_id[question_id]
        hybrid_candidates = methods["scoped_hybrid"]["top_50"]

        input_ids = {
            str(chunk_id)
            for chunk_id in rerank_row.get("input_candidate_ids", [])
        }
        hybrid_ids = {
            str(candidate["chunk_id"])
            for candidate in hybrid_candidates
        }
        if input_ids != hybrid_ids:
            raise ValueError(
                "Cross-Encoder candidate pool does not match Hybrid RRF "
                f"for {question_id}."
            )

        reranked_candidates = ordered_candidates(
            rerank_row["top_30"],
            "cross_encoder_rank",
        )
        metric_row = evaluate_query(
            candidates=reranked_candidates,
            answers=answers,
            target_document_id=document_id,
            chunk_index=chunk_index,
            chunks_by_document=chunks_by_document,
            source_paragraphs=source_paragraphs,
        )
        for metric in RETRIEVAL_METRICS:
            scores["Cross-Encoder"][metric][question_id] = float(
                metric_row[metric]
            )

    contract_count = len(set(document_by_question.values()))
    if contract_count != EXPECTED_CONTRACTS:
        raise ValueError(
            f"Expected {EXPECTED_CONTRACTS} contracts; found {contract_count}."
        )

    return scores, document_by_question


def numeric_or_none(value: Any) -> float | None:
    if value is None or value == "":
        return None

    result = float(value)
    if not np.isfinite(result):
        return None
    return result


def build_answer_scores() -> tuple[
    dict[str, dict[str, dict[str, float | None]]],
    dict[str, str],
]:
    data = load_json(GENERATION_EVAL_PATH)
    rows = data.get("per_question")
    if not isinstance(rows, list):
        raise ValueError("Automated evaluation has no per_question list.")

    conditions = ("dense_rag", "bm25_rag", "eglr_hv")
    scores: dict[str, dict[str, dict[str, float | None]]] = {
        condition: {metric: {} for metric in ANSWER_METRICS}
        for condition in conditions
    }
    document_by_question: dict[str, str] = {}
    seen: dict[str, set[str]] = {
        condition: set() for condition in conditions
    }

    for row in rows:
        condition = str(row.get("condition"))
        if condition not in scores:
            continue

        question_id = str(row["question_id"])
        document_id = str(row["document_id"])

        if row.get("generation_status") != "success":
            raise ValueError(
                f"Generation failed for {condition}, {question_id}."
            )

        seen[condition].add(question_id)
        prior_document = document_by_question.setdefault(
            question_id,
            document_id,
        )
        if prior_document != document_id:
            raise ValueError(
                f"Question {question_id} maps to multiple contracts."
            )

        for metric in ANSWER_METRICS:
            scores[condition][metric][question_id] = numeric_or_none(
                row.get(metric)
            )

    expected_ids = set(document_by_question)
    if len(expected_ids) != EXPECTED_QUESTIONS:
        raise ValueError(
            f"Expected {EXPECTED_QUESTIONS} evaluation questions; "
            f"found {len(expected_ids)}."
        )

    for condition in conditions:
        if seen[condition] != expected_ids:
            raise ValueError(
                f"{condition} does not contain the same 924 questions."
            )

    contract_count = len(set(document_by_question.values()))
    if contract_count != EXPECTED_CONTRACTS:
        raise ValueError(
            f"Expected {EXPECTED_CONTRACTS} contracts; found {contract_count}."
        )

    return scores, document_by_question


def paired_sign_flip_p_value(
    differences: np.ndarray,
    rng: np.random.Generator,
) -> float:
    """Test a mean paired difference by randomly flipping contract signs."""
    if differences.size == 0:
        raise ValueError("Cannot test an empty set of paired differences.")

    observed = abs(float(np.mean(differences)))
    if np.allclose(differences, 0.0):
        return 1.0

    exceedances = 0
    draws_completed = 0

    while draws_completed < SIGN_FLIP_REPLICATES:
        batch_size = min(
            SIGN_FLIP_BATCH_SIZE,
            SIGN_FLIP_REPLICATES - draws_completed,
        )
        signs = rng.choice(
            np.array([-1.0, 1.0]),
            size=(batch_size, len(differences)),
        )
        permuted_means = np.mean(signs * differences, axis=1)
        exceedances += int(
            np.count_nonzero(
                np.abs(permuted_means) >= observed - 1e-15
            )
        )
        draws_completed += batch_size

    # Add-one correction avoids reporting a Monte Carlo p-value of zero.
    return (exceedances + 1) / (SIGN_FLIP_REPLICATES + 1)


def holm_adjust(p_values: list[float]) -> list[float]:
    count = len(p_values)
    order = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [1.0] * count
    running_max = 0.0

    for rank, index in enumerate(order):
        candidate = min(1.0, (count - rank) * p_values[index])
        running_max = max(running_max, candidate)
        adjusted[index] = running_max

    return adjusted


def compare(
    *,
    family: str,
    comparison: str,
    metric: str,
    condition_a: str,
    condition_b: str,
    scores_a: dict[str, float | None],
    scores_b: dict[str, float | None],
    document_by_question: dict[str, str],
    rng: np.random.Generator,
) -> dict[str, Any]:
    paired_questions = sorted(
        question_id
        for question_id in set(scores_a) & set(scores_b)
        if scores_a[question_id] is not None
        and scores_b[question_id] is not None
    )
    if not paired_questions:
        raise ValueError(f"No paired questions for {comparison}, {metric}.")

    values_a: dict[str, list[float]] = defaultdict(list)
    values_b: dict[str, list[float]] = defaultdict(list)

    for question_id in paired_questions:
        document_id = document_by_question[question_id]
        values_a[document_id].append(float(scores_a[question_id]))
        values_b[document_id].append(float(scores_b[question_id]))

    paired_documents = sorted(set(values_a) & set(values_b))
    if len(paired_documents) < 2:
        raise ValueError(
            f"Too few paired contracts for {comparison}, {metric}."
        )

    contract_a = np.array(
        [np.mean(values_a[document_id]) for document_id in paired_documents],
        dtype=float,
    )
    contract_b = np.array(
        [np.mean(values_b[document_id]) for document_id in paired_documents],
        dtype=float,
    )
    differences = contract_b - contract_a

    bootstrap_indices = rng.integers(
        0,
        len(differences),
        size=(BOOTSTRAP_REPLICATES, len(differences)),
    )
    bootstrap_deltas = differences[bootstrap_indices].mean(axis=1)
    ci_low, ci_high = np.percentile(bootstrap_deltas, [2.5, 97.5])

    return {
        "family": family,
        "comparison": comparison,
        "metric": metric,
        "condition_a": condition_a,
        "condition_b": condition_b,
        "questions_paired": len(paired_questions),
        "contracts_paired": len(paired_documents),
        "mean_a_equal_contract_weight": float(np.mean(contract_a)),
        "mean_b_equal_contract_weight": float(np.mean(contract_b)),
        "delta_b_minus_a": float(np.mean(differences)),
        "bootstrap_95_ci_low": float(ci_low),
        "bootstrap_95_ci_high": float(ci_high),
        "paired_sign_flip_p": paired_sign_flip_p_value(differences, rng),
        "holm_adjusted_p": None,
    }


def main() -> None:
    rng = np.random.default_rng(RANDOM_SEED)
    retrieval_scores, retrieval_documents = build_retrieval_scores()
    answer_scores, answer_documents = build_answer_scores()

    if retrieval_documents != answer_documents:
        raise ValueError(
            "Retrieval and generation evaluations do not align by question "
            "and contract."
        )

    results: list[dict[str, Any]] = []

    retrieval_comparisons = (
        ("BM25", "Hybrid RRF", "Hybrid RRF vs BM25"),
        ("Dense", "Hybrid RRF", "Hybrid RRF vs Dense"),
        (
            "Hybrid RRF",
            "Cross-Encoder",
            "Cross-Encoder vs Hybrid RRF",
        ),
    )
    for condition_a, condition_b, label in retrieval_comparisons:
        for metric in RETRIEVAL_METRICS:
            results.append(
                compare(
                    family="retrieval",
                    comparison=label,
                    metric=metric,
                    condition_a=condition_a,
                    condition_b=condition_b,
                    scores_a=retrieval_scores[condition_a][metric],
                    scores_b=retrieval_scores[condition_b][metric],
                    document_by_question=retrieval_documents,
                    rng=rng,
                )
            )

    answer_comparisons = (
        ("dense_rag", "eglr_hv", "EGLR-HV vs Dense RAG"),
        ("bm25_rag", "eglr_hv", "EGLR-HV vs BM25 RAG"),
    )
    for condition_a, condition_b, label in answer_comparisons:
        for metric in ANSWER_METRICS:
            results.append(
                compare(
                    family="generated_answers",
                    comparison=label,
                    metric=metric,
                    condition_a=condition_a,
                    condition_b=condition_b,
                    scores_a=answer_scores[condition_a][metric],
                    scores_b=answer_scores[condition_b][metric],
                    document_by_question=answer_documents,
                    rng=rng,
                )
            )

    for family in ("retrieval", "generated_answers"):
        indices = [
            index
            for index, row in enumerate(results)
            if row["family"] == family
        ]
        adjusted = holm_adjust(
            [results[index]["paired_sign_flip_p"] for index in indices]
        )
        for index, adjusted_p in zip(indices, adjusted):
            results[index]["holm_adjusted_p"] = adjusted_p

    OUTPUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(results[0])

    with OUTPUT_CSV_PATH.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    report = {
        "status": "complete",
        "analysis": "exploratory retrospective paired comparisons",
        "unit_of_analysis": (
            "Contract. Question metrics are averaged within contract; "
            "contracts receive equal weight."
        ),
        "confidence_interval": (
            "95% paired percentile bootstrap over contracts."
        ),
        "hypothesis_test": (
            "Two-sided Monte Carlo paired sign-flip test on the mean "
            "contract-level difference. This assumes contract-level "
            "differences are sign-exchangeable under the null."
        ),
        "multiple_comparison_correction": (
            "Holm correction separately within retrieval and "
            "generated-answer comparison families."
        ),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "sign_flip_replicates": SIGN_FLIP_REPLICATES,
        "random_seed": RANDOM_SEED,
        "limitations": [
            "These are post hoc exploratory tests, not preregistered.",
            (
                "Operational hallucination rate uses automated NLI labels; "
                "it is not a human-rated measure of legal correctness."
            ),
            (
                "Verification OFF/ON on fixed answers is not tested here "
                "as a causal reduction in unsupported claims."
            ),
        ],
        "results": results,
    }
    OUTPUT_JSON_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("EXPLORATORY CONTRACT-LEVEL STATISTICAL ANALYSIS")
    print("Question-level results are averaged within each contract.")
    print("Contracts receive equal weight; Δ is condition B minus A.")
    print("95% paired bootstrap CIs; paired sign-flip tests.")
    print("Holm correction is applied separately within each family.")
    print(
        f"Bootstrap resamples: {BOOTSTRAP_REPLICATES}; "
        f"sign flips: {SIGN_FLIP_REPLICATES}; seed: {RANDOM_SEED}"
    )
    print()
    print(
        f"{'Family':<19} {'Comparison':<31} {'Metric':<38} "
        f"{'Q':>4} {'Contracts':>9} {'A mean':>9} {'B mean':>9} "
        f"{'Delta':>9} {'95% CI':>21} {'p':>9} {'Holm p':>9}"
    )
    print("-" * 178)

    for row in results:
        interval = (
            f"[{row['bootstrap_95_ci_low']:.4f}, "
            f"{row['bootstrap_95_ci_high']:.4f}]"
        )
        print(
            f"{row['family']:<19} "
            f"{row['comparison']:<31} "
            f"{row['metric']:<38} "
            f"{row['questions_paired']:>4} "
            f"{row['contracts_paired']:>9} "
            f"{row['mean_a_equal_contract_weight']:>9.4f} "
            f"{row['mean_b_equal_contract_weight']:>9.4f} "
            f"{row['delta_b_minus_a']:>9.4f} "
            f"{interval:>21} "
            f"{row['paired_sign_flip_p']:>9.4g} "
            f"{row['holm_adjusted_p']:>9.4g}"
        )

    print()
    print(f"CSV output: {OUTPUT_CSV_PATH}")
    print(f"JSON output: {OUTPUT_JSON_PATH}")
    print("No API calls were made.")
    print("STATISTICAL ANALYSIS: PASS")


if __name__ == "__main__":
    main()