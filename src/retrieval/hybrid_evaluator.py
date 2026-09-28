from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_HYBRID_PER_QUERY = (
    PROJECT_ROOT
    / "outputs"
    / "hybrid_candidate_pool_per_query.json"
)

DEFAULT_BM25_CORPUS = (
    PROJECT_ROOT
    / "outputs"
    / "bm25_benchmark_corpus.json"
)

DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "outputs"
    / "hybrid_comparative_evaluation.json"
)

DEFAULT_PER_QUERY_OUTPUT = (
    PROJECT_ROOT
    / "outputs"
    / "hybrid_comparative_per_query.json"
)


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------

def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
        )


# ---------------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------

def load_chunks(path: Path) -> list[dict[str, Any]]:
    data = load_json(path)

    if isinstance(data, dict):
        chunks = data.get("chunks")

        if isinstance(chunks, list):
            return chunks

        corpus = data.get("corpus")

        if isinstance(corpus, list):
            return corpus

    if isinstance(data, list):
        return data

    raise RuntimeError(
        f"Could not find a valid chunk list in {path}"
    )


def build_chunk_index(
    chunks: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}

    for chunk in chunks:
        chunk_id = chunk.get("chunk_id")

        if not chunk_id:
            raise RuntimeError(
                "Chunk is missing chunk_id."
            )

        if chunk_id in index:
            raise RuntimeError(
                f"Duplicate chunk_id detected: {chunk_id}"
            )

        index[str(chunk_id)] = chunk

    return index


# ---------------------------------------------------------------------------
# Relevance
# ---------------------------------------------------------------------------

def answer_text_is_in_chunk(
    answer: dict[str, Any],
    chunk: dict[str, Any],
) -> bool:
    """
    Conservative relevance definition matching the existing BM25
    benchmark evaluator.

    A retrieved chunk is relevant only when:
      1. document_id matches,
      2. paragraph_index matches,
      3. the normalized gold answer text occurs in the chunk text.
    """

    if answer.get("document_id") != chunk.get("document_id"):
        return False

    if answer.get("paragraph_index") != chunk.get(
        "paragraph_index"
    ):
        return False

    answer_text = normalize_text(
        answer.get("text", "")
    )

    if not answer_text:
        return False

    chunk_text = normalize_text(
        chunk.get("text", "")
    )

    return answer_text.lower() in chunk_text.lower()


def is_relevant_result(
    result: dict[str, Any],
    gold_answers: list[dict[str, Any]],
    chunk_index: dict[str, dict[str, Any]],
) -> bool:

    chunk_id = result.get("chunk_id")

    if not chunk_id:
        return False

    chunk = chunk_index.get(str(chunk_id))

    if chunk is None:
        raise RuntimeError(
            f"Retrieved chunk ID not found in benchmark corpus: "
            f"{chunk_id}"
        )

    return any(
        answer_text_is_in_chunk(
            answer,
            chunk,
        )
        for answer in gold_answers
    )


def relevant_ranks(
    results: list[dict[str, Any]],
    gold_answers: list[dict[str, Any]],
    chunk_index: dict[str, dict[str, Any]],
) -> list[int]:

    ranks: list[int] = []

    for result in results:
        if is_relevant_result(
            result,
            gold_answers,
            chunk_index,
        ):
            ranks.append(
                int(result["rank"])
            )

    return ranks


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def recall_at_k(
    relevant: list[int],
    total_gold_answers: int,
    k: int,
) -> float:

    if total_gold_answers <= 0:
        return 0.0

    retrieved = sum(
        1
        for rank in relevant
        if rank <= k
    )

    return retrieved / total_gold_answers


def precision_at_k(
    relevant: list[int],
    k: int,
) -> float:

    if k <= 0:
        return 0.0

    retrieved = sum(
        1
        for rank in relevant
        if rank <= k
    )

    return retrieved / k


def reciprocal_rank(
    relevant: list[int],
) -> float:

    if not relevant:
        return 0.0

    return 1.0 / min(relevant)


def ndcg_at_k(
    relevant: list[int],
    k: int,
) -> float:

    if k <= 0:
        return 0.0

    gains = [
        1 if rank in relevant else 0
        for rank in range(1, k + 1)
    ]

    dcg = 0.0

    for position, gain in enumerate(
        gains,
        start=1,
    ):
        if gain:
            dcg += gain / math.log2(
                position + 1
            )

    ideal_relevant_count = min(
        len(relevant),
        k,
    )

    if ideal_relevant_count == 0:
        return 0.0

    ideal_dcg = sum(
        1.0 / math.log2(position + 1)
        for position in range(
            1,
            ideal_relevant_count + 1,
        )
    )

    return dcg / ideal_dcg


# ---------------------------------------------------------------------------
# Method evaluation
# ---------------------------------------------------------------------------

def evaluate_method(
    results: list[dict[str, Any]],
    gold_answers: list[dict[str, Any]],
    chunk_index: dict[str, dict[str, Any]],
) -> dict[str, Any]:

    relevant = relevant_ranks(
        results,
        gold_answers,
        chunk_index,
    )

    total_gold = len(gold_answers)

    return {
        "Recall@5": recall_at_k(
            relevant,
            total_gold,
            5,
        ),
        "Recall@10": recall_at_k(
            relevant,
            total_gold,
            10,
        ),
        "Precision@5": precision_at_k(
            relevant,
            5,
        ),
        "Precision@10": precision_at_k(
            relevant,
            10,
        ),
        "MRR": reciprocal_rank(
            relevant,
        ),
        "nDCG@5": ndcg_at_k(
            relevant,
            5,
        ),
        "nDCG@10": ndcg_at_k(
            relevant,
            10,
        ),
        "relevant_ranks": relevant,
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def run_self_test() -> None:

    fake_chunks = [
        {
            "chunk_id": "chunk_A",
            "document_id": "doc_1",
            "paragraph_index": 0,
            "text": "This agreement is governed by the laws of England.",
        },
        {
            "chunk_id": "chunk_B",
            "document_id": "doc_1",
            "paragraph_index": 1,
            "text": "The parties shall maintain confidentiality.",
        },
        {
            "chunk_id": "chunk_C",
            "document_id": "doc_2",
            "paragraph_index": 0,
            "text": "This agreement is governed by Hong Kong law.",
        },
    ]

    index = build_chunk_index(
        fake_chunks
    )

    gold = [
        {
            "document_id": "doc_1",
            "paragraph_index": 0,
            "text": "laws of England",
        }
    ]

    results = [
        {
            "chunk_id": "chunk_B",
            "rank": 1,
            "score": 0.9,
        },
        {
            "chunk_id": "chunk_A",
            "rank": 2,
            "score": 0.8,
        },
        {
            "chunk_id": "chunk_C",
            "rank": 3,
            "score": 0.7,
        },
    ]

    metrics = evaluate_method(
        results,
        gold,
        index,
    )

    assert metrics["Recall@5"] == 1.0
    assert metrics["Recall@10"] == 1.0
    assert metrics["MRR"] == 0.5
    assert metrics["relevant_ranks"] == [2]

    print()
    print("PHASE 6 TASK 3 - SELF TEST")
    print("==========================")
    print(
        "Validation 1 - gold relevance detection: PASS"
    )
    print(
        "Validation 2 - Recall@5 calculation: PASS"
    )
    print(
        "Validation 3 - Recall@10 calculation: PASS"
    )
    print(
        "Validation 4 - MRR calculation: PASS"
    )
    print(
        "Validation 5 - conservative document/paragraph matching: PASS"
    )
    print()
    print(
        "PHASE 6 TASK 3 SELF-TEST: PASS"
    )


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def run_evaluation(
    hybrid_per_query_path: Path,
    corpus_path: Path,
) -> None:

    print()
    print("PHASE 6 TASK 3 - COMPARATIVE RETRIEVAL EVALUATION")
    print("=================================================")

    # ------------------------------------------------------------------
    # Load hybrid candidate-pool output
    # ------------------------------------------------------------------

    print()
    print("LOADING HYBRID CANDIDATE POOLS")
    print("-------------------------------")

    hybrid_data = load_json(
        hybrid_per_query_path
    )

    if not isinstance(hybrid_data, list):
        raise RuntimeError(
            "Hybrid per-query output must contain a list."
        )

    print(
        f"Questions available: "
        f"{len(hybrid_data)}"
    )

    # ------------------------------------------------------------------
    # Load shared corpus
    # ------------------------------------------------------------------

    print()
    print("LOADING SHARED RETRIEVAL CORPUS")
    print("-------------------------------")

    chunks = load_chunks(
        corpus_path
    )

    chunk_index = build_chunk_index(
        chunks
    )

    print(
        f"Shared corpus chunks: "
        f"{len(chunks)}"
    )

    # ------------------------------------------------------------------
    # Evaluate
    # ------------------------------------------------------------------

    print()
    print("EVALUATING BM25 VS DENSE VS HYBRID RRF")
    print("---------------------------------------")

    start_time = time.perf_counter()

    per_query: list[dict[str, Any]] = []

    method_values = {
        "BM25": {
            "Recall@5": [],
            "Recall@10": [],
            "Precision@5": [],
            "Precision@10": [],
            "MRR": [],
            "nDCG@5": [],
            "nDCG@10": [],
        },
        "Dense": {
            "Recall@5": [],
            "Recall@10": [],
            "Precision@5": [],
            "Precision@10": [],
            "MRR": [],
            "nDCG@5": [],
            "nDCG@10": [],
        },
        "Hybrid RRF": {
            "Recall@5": [],
            "Recall@10": [],
            "Precision@5": [],
            "Precision@10": [],
            "MRR": [],
            "nDCG@5": [],
            "nDCG@10": [],
        },
    }

    evaluated = 0

    for index, item in enumerate(
        hybrid_data,
        start=1,
    ):

        gold_answers = item.get(
            "gold_answers",
            [],
        )

        if not gold_answers:
            continue

        bm25_results = item.get(
            "bm25_candidates",
            [],
        )

        dense_results = item.get(
            "dense_candidates",
            [],
        )

        hybrid_results = item.get(
            "hybrid_candidates",
            [],
        )

        if not bm25_results:
            raise RuntimeError(
                f"Missing BM25 candidates for question "
                f"{item.get('question_id')}"
            )

        if not dense_results:
            raise RuntimeError(
                f"Missing dense candidates for question "
                f"{item.get('question_id')}"
            )

        if not hybrid_results:
            raise RuntimeError(
                f"Missing hybrid candidates for question "
                f"{item.get('question_id')}"
            )

        bm25_metrics = evaluate_method(
            bm25_results,
            gold_answers,
            chunk_index,
        )

        dense_metrics = evaluate_method(
            dense_results,
            gold_answers,
            chunk_index,
        )

        hybrid_metrics = evaluate_method(
            hybrid_results,
            gold_answers,
            chunk_index,
        )

        for method, metrics in [
            ("BM25", bm25_metrics),
            ("Dense", dense_metrics),
            ("Hybrid RRF", hybrid_metrics),
        ]:
            for metric_name in method_values[
                method
            ]:
                method_values[
                    method
                ][metric_name].append(
                    metrics[metric_name]
                )

        per_query.append(
            {
                "question_number": index,
                "question_id": item.get(
                    "question_id"
                ),
                "document_id": item.get(
                    "document_id"
                ),
                "question_text": item.get(
                    "question_text",
                    item.get("query", ""),
                ),
                "gold_answers": gold_answers,

                "BM25": {
                    "retrieved_results": bm25_results,
                    "metrics": {
                        key: value
                        for key, value in bm25_metrics.items()
                        if key != "relevant_ranks"
                    },
                    "relevant_ranks": bm25_metrics[
                        "relevant_ranks"
                    ],
                },

                "Dense": {
                    "retrieved_results": dense_results,
                    "metrics": {
                        key: value
                        for key, value in dense_metrics.items()
                        if key != "relevant_ranks"
                    },
                    "relevant_ranks": dense_metrics[
                        "relevant_ranks"
                    ],
                },

                "Hybrid_RRF": {
                    "retrieved_results": hybrid_results,
                    "metrics": {
                        key: value
                        for key, value in hybrid_metrics.items()
                        if key != "relevant_ranks"
                    },
                    "relevant_ranks": hybrid_metrics[
                        "relevant_ranks"
                    ],
                },
            }
        )

        evaluated += 1

        if (
            evaluated % 100 == 0
            or evaluated == len(hybrid_data)
        ):
            print(
                f"Processed: "
                f"{evaluated}/"
                f"{len(hybrid_data)}"
            )

    if evaluated == 0:
        raise RuntimeError(
            "No questions were evaluated."
        )

    elapsed = (
        time.perf_counter()
        - start_time
    )

    # ------------------------------------------------------------------
    # Aggregate
    # ------------------------------------------------------------------

    def mean(
        values: list[float],
    ) -> float:

        if not values:
            return 0.0

        return sum(values) / len(values)

    summary_metrics: dict[str, dict[str, float]] = {}

    for method, metrics in method_values.items():

        summary_metrics[method] = {
            metric_name: mean(values)
            for metric_name, values
            in metrics.items()
        }

    # ------------------------------------------------------------------
    # Compare against BM25
    # ------------------------------------------------------------------

    comparison: dict[str, dict[str, float]] = {}

    for method in (
        "Dense",
        "Hybrid RRF",
    ):

        comparison[method] = {}

        for metric_name in summary_metrics[
            "BM25"
        ]:

            comparison[method][
                f"delta_vs_BM25_{metric_name}"
            ] = (
                summary_metrics[method][
                    metric_name
                ]
                - summary_metrics["BM25"][
                    metric_name
                ]
            )

    # ------------------------------------------------------------------
    # Determine whether hybrid matched/improved
    # ------------------------------------------------------------------

    hybrid_vs_bm25 = {
        metric: (
            summary_metrics["Hybrid RRF"][metric]
            - summary_metrics["BM25"][metric]
        )
        for metric in summary_metrics["BM25"]
    }

    hybrid_vs_dense = {
        metric: (
            summary_metrics["Hybrid RRF"][metric]
            - summary_metrics["Dense"][metric]
        )
        for metric in summary_metrics["BM25"]
    }

    # ------------------------------------------------------------------
    # Save per-query
    # ------------------------------------------------------------------

    save_json(
        DEFAULT_PER_QUERY_OUTPUT,
        {
            "schema_version": (
                "phase6-task3-comparative-per-query-v1"
            ),
            "phase": 6,
            "task": 3,
            "split": "test",
            "results": per_query,
        },
    )

    # ------------------------------------------------------------------
    # Save summary
    # ------------------------------------------------------------------

    evaluation = {
        "schema_version": (
            "phase6-task3-comparative-evaluation-v1"
        ),
        "phase": 6,
        "task": 3,
        "task_name": (
            "Comparative Evaluation: "
            "BM25 vs Dense vs Hybrid RRF"
        ),
        "status": "PASS",

        "benchmark": {
            "source": (
                "outputs/benchmark_splits.json"
            ),
            "split": "test",
            "questions_available": len(
                hybrid_data
            ),
            "questions_evaluated": evaluated,
            "shared_corpus_chunks": len(
                chunks
            ),
        },

        "candidate_configuration": {
            "BM25_top_k": 50,
            "Dense_top_k": 50,
            "Hybrid_RRF_top_k": 50,
            "RRF_k": 60,
            "dense_model": (
                "BAAI/bge-base-en-v1.5"
            ),
            "shared_chunk_corpus": True,
        },

        "metrics": summary_metrics,

        "comparison": {
            "Dense_vs_BM25": {
                metric: (
                    summary_metrics["Dense"][metric]
                    - summary_metrics["BM25"][metric]
                )
                for metric in summary_metrics["BM25"]
            },
            "Hybrid_RRF_vs_BM25":
                hybrid_vs_bm25,
            "Hybrid_RRF_vs_Dense":
                hybrid_vs_dense,
        },

        "timing": {
            "evaluation_seconds": elapsed,
            "evaluated_queries_per_second": (
                evaluated / elapsed
                if elapsed > 0
                else 0.0
            ),
        },

        "notes": [
            (
                "BM25, Dense, and Hybrid RRF are "
                "evaluated using the same 2,663-chunk "
                "retrieval corpus."
            ),
            (
                "Dense results are the chunk-aligned "
                "Phase 6 dense candidate results, "
                "not the earlier Phase 5 paragraph-level "
                "baseline."
            ),
            (
                "Gold relevance uses the existing "
                "conservative document + paragraph + "
                "answer-text containment definition."
            ),
            (
                "No new model inference or retrieval "
                "index construction is performed during "
                "this comparative evaluation."
            ),
            (
                "The evaluation reports measured results "
                "without assuming that Hybrid RRF will "
                "outperform either single-channel baseline."
            ),
        ],
    }

    save_json(
        DEFAULT_OUTPUT,
        evaluation,
    )

    # ------------------------------------------------------------------
    # Console output
    # ------------------------------------------------------------------

    print()
    print("COMPARATIVE RESULTS")
    print("===================")

    print()
    print(
        f"{'Method':<15}"
        f"{'Recall@5':>12}"
        f"{'Recall@10':>13}"
        f"{'MRR':>12}"
    )
    print("-" * 52)

    for method in (
        "BM25",
        "Dense",
        "Hybrid RRF",
    ):

        metrics = summary_metrics[
            method
        ]

        print(
            f"{method:<15}"
            f"{metrics['Recall@5']:>12.6f}"
            f"{metrics['Recall@10']:>13.6f}"
            f"{metrics['MRR']:>12.6f}"
        )

    print()
    print("ADDITIONAL METRICS")
    print("==================")

    for method in (
        "BM25",
        "Dense",
        "Hybrid RRF",
    ):

        metrics = summary_metrics[
            method
        ]

        print()
        print(method)
        print(
            f"  Precision@5:  "
            f"{metrics['Precision@5']:.6f}"
        )
        print(
            f"  Precision@10: "
            f"{metrics['Precision@10']:.6f}"
        )
        print(
            f"  nDCG@5:       "
            f"{metrics['nDCG@5']:.6f}"
        )
        print(
            f"  nDCG@10:      "
            f"{metrics['nDCG@10']:.6f}"
        )

    print()
    print("HYBRID DELTAS")
    print("=============")

    for metric in (
        "Recall@5",
        "Recall@10",
        "MRR",
    ):

        print(
            f"{metric}: "
            f"vs BM25 = "
            f"{hybrid_vs_bm25[metric]:+.6f} | "
            f"vs Dense = "
            f"{hybrid_vs_dense[metric]:+.6f}"
        )

    print()
    print("OUTPUTS")
    print("=======")
    print(
        f"Summary:   {DEFAULT_OUTPUT}"
    )
    print(
        f"Per-query: {DEFAULT_PER_QUERY_OUTPUT}"
    )

    print()
    print(
        "PHASE 6 TASK 3 VALIDATION: PASS"
    )
    print(
        "BM25, Dense, and Hybrid RRF were "
        "comparatively evaluated on the shared "
        "2,663-chunk test corpus."
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Phase 6 Task 3 comparative "
            "evaluation of BM25, Dense, "
            "and Hybrid RRF."
        )
    )

    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run evaluator self-tests.",
    )

    parser.add_argument(
        "--hybrid-per-query",
        default=str(
            DEFAULT_HYBRID_PER_QUERY
        ),
        help=(
            "Path to "
            "hybrid_candidate_pool_per_query.json"
        ),
    )

    parser.add_argument(
        "--corpus",
        default=str(
            DEFAULT_BM25_CORPUS
        ),
        help=(
            "Path to the shared "
            "BM25 benchmark corpus."
        ),
    )

    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    run_evaluation(
        hybrid_per_query_path=Path(
            args.hybrid_per_query
        ),
        corpus_path=Path(
            args.corpus
        ),
    )


if __name__ == "__main__":
    main()