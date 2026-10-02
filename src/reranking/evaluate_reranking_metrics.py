from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs"

BENCHMARK_SPLITS_PATH = OUTPUT_DIR / "benchmark_splits.json"
SHARED_CORPUS_PATH = OUTPUT_DIR / "bm25_benchmark_corpus.json"

FROZEN_POOL_PATH = (
    OUTPUT_DIR / "frozen_hybrid_candidate_pool.json"
)

RERANKED_PATH = (
    OUTPUT_DIR / "phase7_task2_reranked_per_query.json"
)

OUTPUT_PATH = (
    OUTPUT_DIR / "phase7_task4_reranking_metrics.json"
)


EXPECTED_QUESTIONS = 924
EXPECTED_RRF_CANDIDATES = 50


# ============================================================
# JSON UTILITIES
# ============================================================

def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def save_json(
    data: dict[str, Any],
    path: Path,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""

    return " ".join(
        value.replace("\n", " ")
        .split()
    ).strip()


# ============================================================
# BENCHMARK
# ============================================================

def get_test_split(
    benchmark: dict[str, Any],
) -> dict[str, Any]:

    splits = benchmark.get("splits")

    if not isinstance(splits, dict):
        raise ValueError(
            "Benchmark is missing 'splits'."
        )

    test_split = splits.get("test")

    if not isinstance(test_split, dict):
        raise ValueError(
            "Benchmark is missing test split."
        )

    return test_split


def build_gold_answer_map(
    test_split: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:

    gold: dict[str, list[dict[str, Any]]] = {}

    for answer in test_split.get(
        "ground_truth_answers",
        [],
    ):

        if not isinstance(answer, dict):
            continue

        if answer.get(
            "answer_status"
        ) != "valid":
            continue

        question_id = answer.get(
            "question_id"
        )

        if not isinstance(question_id, str):
            continue

        gold.setdefault(
            question_id,
            [],
        ).append(answer)

    return gold


# ============================================================
# CORPUS
# ============================================================

def build_chunk_map(
    corpus: dict[str, Any],
) -> dict[str, dict[str, Any]]:

    chunks = corpus.get("chunks")

    if not isinstance(chunks, list):
        raise ValueError(
            "Shared corpus does not contain "
            "a valid 'chunks' list."
        )

    chunk_map: dict[str, dict[str, Any]] = {}

    for index, chunk in enumerate(chunks):

        if not isinstance(chunk, dict):
            raise ValueError(
                f"Corpus chunk {index} is not an object."
            )

        chunk_id = chunk.get("chunk_id")

        if not isinstance(chunk_id, str):
            raise ValueError(
                f"Corpus chunk {index} has no valid chunk_id."
            )

        if chunk_id in chunk_map:
            raise ValueError(
                f"Duplicate chunk_id detected: {chunk_id}"
            )

        chunk_map[chunk_id] = chunk

    return chunk_map


# ============================================================
# GOLD RELEVANCE
# ============================================================

def answer_matches_chunk(
    answer: dict[str, Any],
    chunk: dict[str, Any],
) -> bool:

    answer_document = answer.get(
        "document_id"
    )

    chunk_document = chunk.get(
        "document_id"
    )

    if answer_document != chunk_document:
        return False

    answer_paragraph = answer.get(
        "paragraph_index"
    )

    chunk_paragraph = chunk.get(
        "paragraph_index"
    )

    if (
        answer_paragraph is not None
        and chunk_paragraph is not None
        and answer_paragraph != chunk_paragraph
    ):
        return False

    answer_text = normalize_text(
        answer.get("text", "")
    )

    chunk_text = normalize_text(
        chunk.get("text", "")
    )

    if not answer_text or not chunk_text:
        return False

    return (
        answer_text.lower()
        in chunk_text.lower()
    )


def chunk_is_relevant(
    chunk_id: str,
    gold_answers: list[dict[str, Any]],
    chunk_map: dict[str, dict[str, Any]],
) -> bool:

    chunk = chunk_map.get(chunk_id)

    if chunk is None:
        raise ValueError(
            f"Chunk ID not found in corpus: {chunk_id}"
        )

    return any(
        answer_matches_chunk(
            answer,
            chunk,
        )
        for answer in gold_answers
    )


# ============================================================
# RANKING METRICS
# ============================================================

def precision_at_k(
    relevance: list[int],
    k: int,
) -> float:

    if k <= 0:
        raise ValueError(
            "k must be positive."
        )

    top = relevance[:k]

    if not top:
        return 0.0

    return sum(top) / k


def ndcg_at_k(
    relevance: list[int],
    k: int,
) -> float:

    top = relevance[:k]

    if not top:
        return 0.0

    dcg = 0.0

    for rank, rel in enumerate(
        top,
        start=1,
    ):

        if rel <= 0:
            continue

        dcg += (
            (2**rel - 1)
            / math.log2(rank + 1)
        )

    ideal = sorted(
        top,
        reverse=True,
    )

    idcg = 0.0

    for rank, rel in enumerate(
        ideal,
        start=1,
    ):

        if rel <= 0:
            continue

        idcg += (
            (2**rel - 1)
            / math.log2(rank + 1)
        )

    if idcg == 0:
        return 0.0

    return dcg / idcg


def mean(values: list[float]) -> float:

    if not values:
        return 0.0

    return sum(values) / len(values)


# ============================================================
# RERANKED OUTPUT NORMALIZATION
# ============================================================

def extract_candidate_id(
    item: Any,
) -> str | None:

    if isinstance(item, str):
        return item

    if not isinstance(item, dict):
        return None

    possible_keys = [
        "chunk_id",
        "candidate_chunk_id",
        "reranked_chunk_id",
        "id",
    ]

    for key in possible_keys:

        value = item.get(key)

        if isinstance(value, str):
            return value

    return None


def extract_reranked_ids(
    query_result: dict[str, Any],
) -> list[str]:

    """
    Extract reranked candidate IDs from the Phase 7
    Task 2 per-query output.

    The function supports the common list representations
    used by the reranking artifact while preserving the
    stored ranking order.
    """

    possible_list_keys = [
        "reranked_candidates",
        "top_30_candidates",
        "top_30",
        "candidates",
        "evidence_candidates",
        "top_5_evidence",
    ]

    for key in possible_list_keys:

        value = query_result.get(key)

        if not isinstance(value, list):
            continue

        ids: list[str] = []

        for item in value:

            chunk_id = extract_candidate_id(
                item
            )

            if chunk_id is not None:
                ids.append(chunk_id)

        if ids:
            return ids

    possible_id_list_keys = [
        "reranked_chunk_ids",
        "top_30_chunk_ids",
        "top_5_chunk_ids",
        "evidence_chunk_ids",
    ]

    for key in possible_id_list_keys:

        value = query_result.get(key)

        if isinstance(value, list):

            ids = [
                value_item
                for value_item in value
                if isinstance(
                    value_item,
                    str,
                )
            ]

            if ids:
                return ids

    raise ValueError(
        "Could not locate reranked candidate IDs "
        f"for question: "
        f"{query_result.get('question_id')}"
    )


def extract_reranked_query_map(
    data: Any,
) -> dict[str, list[str]]:

    if isinstance(data, list):

        query_entries = data

    elif isinstance(data, dict):

        query_entries = data.get(
            "queries"
        )

        if query_entries is None:
            query_entries = data.get(
                "per_query"
            )

        if query_entries is None:
            query_entries = data.get(
                "results"
            )

    else:
        query_entries = None

    if not isinstance(
        query_entries,
        list,
    ):
        raise ValueError(
            "Reranked output does not contain "
            "a recognized query list."
        )

    result: dict[str, list[str]] = {}

    for entry in query_entries:

        if not isinstance(entry, dict):
            raise ValueError(
                "Reranked query entry is not an object."
            )

        question_id = entry.get(
            "question_id"
        )

        if not isinstance(question_id, str):
            raise ValueError(
                "Reranked query entry is missing question_id."
            )

        if question_id in result:
            raise ValueError(
                f"Duplicate reranked question_id: "
                f"{question_id}"
            )

        result[question_id] = (
            extract_reranked_ids(entry)
        )

    return result


# ============================================================
# MAIN EVALUATION
# ============================================================

def run_evaluation() -> dict[str, Any]:

    print()
    print("PHASE 7 TASK 4 - RERANKING METRICS")
    print("===================================")
    print()

    # --------------------------------------------------------
    # Load benchmark
    # --------------------------------------------------------

    print("LOADING BENCHMARK")
    print("-----------------")

    benchmark = load_json(
        BENCHMARK_SPLITS_PATH
    )

    test_split = get_test_split(
        benchmark
    )

    gold_map = build_gold_answer_map(
        test_split
    )

    print(
        f"Questions with valid gold answers: "
        f"{len(gold_map)}"
    )

    if len(gold_map) != EXPECTED_QUESTIONS:
        raise ValueError(
            "Unexpected evaluation population: "
            f"{len(gold_map)} "
            f"(expected {EXPECTED_QUESTIONS})"
        )

    # --------------------------------------------------------
    # Load shared corpus
    # --------------------------------------------------------

    corpus = load_json(
        SHARED_CORPUS_PATH
    )

    chunk_map = build_chunk_map(
        corpus
    )

    print(
        f"Shared corpus chunks: "
        f"{len(chunk_map)}"
    )

    # --------------------------------------------------------
    # Load frozen RRF pool
    # --------------------------------------------------------

    frozen = load_json(
        FROZEN_POOL_PATH
    )

    frozen_queries = frozen.get(
        "queries"
    )

    if not isinstance(
        frozen_queries,
        list,
    ):
        raise ValueError(
            "Frozen pool does not contain queries."
        )

    if len(frozen_queries) != EXPECTED_QUESTIONS:
        raise ValueError(
            "Frozen pool question count mismatch: "
            f"{len(frozen_queries)}"
        )

    rrf_map: dict[str, list[str]] = {}

    for query in frozen_queries:

        question_id = query.get(
            "question_id"
        )

        candidate_ids = query.get(
            "candidate_chunk_ids"
        )

        if not isinstance(
            question_id,
            str,
        ):
            raise ValueError(
                "Frozen query missing question_id."
            )

        if not isinstance(
            candidate_ids,
            list,
        ):
            raise ValueError(
                f"Frozen query {question_id} "
                "missing candidate_chunk_ids."
            )

        if len(candidate_ids) != EXPECTED_RRF_CANDIDATES:
            raise ValueError(
                f"Question {question_id} has "
                f"{len(candidate_ids)} candidates; "
                f"expected {EXPECTED_RRF_CANDIDATES}."
            )

        rrf_map[question_id] = candidate_ids

    print(
        "Frozen RRF candidate pool: PASS"
    )

    # --------------------------------------------------------
    # Load reranked output
    # --------------------------------------------------------

    reranked_data = load_json(
        RERANKED_PATH
    )

    reranked_map = (
        extract_reranked_query_map(
            reranked_data
        )
    )

    print(
        f"Reranked questions: "
        f"{len(reranked_map)}"
    )

    if set(rrf_map) != set(reranked_map):
        missing = sorted(
            set(rrf_map) - set(reranked_map)
        )

        extra = sorted(
            set(reranked_map) - set(rrf_map)
        )

        raise ValueError(
            "RRF and reranked question IDs do not match. "
            f"Missing={len(missing)}, "
            f"Extra={len(extra)}"
        )

    print(
        "Reranked query alignment: PASS"
    )

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    rrf_precision3: list[float] = []
    reranked_precision3: list[float] = []

    rrf_ndcg5: list[float] = []
    reranked_ndcg5: list[float] = []

    per_query: list[dict[str, Any]] = []

    print()
    print("EVALUATING 924 QUESTIONS")
    print("------------------------")

    for counter, question_id in enumerate(
        rrf_map,
        start=1,
    ):

        gold_answers = gold_map.get(
            question_id,
            [],
        )

        if not gold_answers:
            continue

        rrf_ids = rrf_map[
            question_id
        ]

        reranked_ids = reranked_map[
            question_id
        ]

        # RRF baseline
        rrf_relevance = [
            int(
                chunk_is_relevant(
                    chunk_id,
                    gold_answers,
                    chunk_map,
                )
            )
            for chunk_id in rrf_ids
        ]

        # Reranked result
        reranked_relevance = [
            int(
                chunk_is_relevant(
                    chunk_id,
                    gold_answers,
                    chunk_map,
                )
            )
            for chunk_id in reranked_ids
        ]

        rrf_p3 = precision_at_k(
            rrf_relevance,
            3,
        )

        reranked_p3 = precision_at_k(
            reranked_relevance,
            3,
        )

        rrf_n5 = ndcg_at_k(
            rrf_relevance,
            5,
        )

        reranked_n5 = ndcg_at_k(
            reranked_relevance,
            5,
        )

        rrf_precision3.append(
            rrf_p3
        )

        reranked_precision3.append(
            reranked_p3
        )

        rrf_ndcg5.append(
            rrf_n5
        )

        reranked_ndcg5.append(
            reranked_n5
        )

        per_query.append(
            {
                "question_id": question_id,
                "rrf": {
                    "precision_at_3": rrf_p3,
                    "ndcg_at_5": rrf_n5,
                    "relevance_at_5": rrf_relevance[:5],
                },
                "reranked": {
                    "precision_at_3": reranked_p3,
                    "ndcg_at_5": reranked_n5,
                    "relevance_at_5": reranked_relevance[:5],
                },
                "absolute_gain": {
                    "precision_at_3": (
                        reranked_p3 - rrf_p3
                    ),
                    "ndcg_at_5": (
                        reranked_n5 - rrf_n5
                    ),
                },
            }
        )

        if counter % 100 == 0:
            print(
                f"Processed: {counter}/"
                f"{len(rrf_map)}"
            )

    # --------------------------------------------------------
    # Aggregate metrics
    # --------------------------------------------------------

    rrf_p3_mean = mean(
        rrf_precision3
    )

    reranked_p3_mean = mean(
        reranked_precision3
    )

    rrf_n5_mean = mean(
        rrf_ndcg5
    )

    reranked_n5_mean = mean(
        reranked_ndcg5
    )

    precision3_gain = (
        reranked_p3_mean
        - rrf_p3_mean
    )

    ndcg5_gain = (
        reranked_n5_mean
        - rrf_n5_mean
    )

    output = {
        "schema_version": (
            "phase7-task4-reranking-metrics-v1"
        ),
        "phase": 7,
        "task": 4,
        "task_name": (
            "Evaluate nDCG@5 and Precision@3 gains"
        ),
        "status": "PASS",
        "evaluation": {
            "dataset": "CUAD",
            "split": "test",
            "question_count": len(per_query),
            "shared_corpus_chunks": len(chunk_map),
            "rrf_candidates_per_question": 50,
            "reranked_model": (
                "cross-encoder/"
                "ms-marco-MiniLM-L-6-v2"
            ),
        },
        "metrics": {
            "precision_at_3": {
                "rrf": rrf_p3_mean,
                "reranked": reranked_p3_mean,
                "absolute_gain": precision3_gain,
            },
            "ndcg_at_5": {
                "rrf": rrf_n5_mean,
                "reranked": reranked_n5_mean,
                "absolute_gain": ndcg5_gain,
            },
        },
        "per_query": per_query,
    }

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    if len(per_query) != EXPECTED_QUESTIONS:
        raise AssertionError(
            "Per-query evaluation count mismatch."
        )

    for metric_name in [
        "precision_at_3",
        "ndcg_at_5",
    ]:

        metric = output[
            "metrics"
        ][metric_name]

        for key in [
            "rrf",
            "reranked",
            "absolute_gain",
        ]:

            if not isinstance(
                metric[key],
                (int, float),
            ):
                raise AssertionError(
                    f"Invalid metric value: "
                    f"{metric_name}.{key}"
                )

    save_json(
        output,
        OUTPUT_PATH,
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print()
    print("RESULTS")
    print("-------")

    print(
        f"RRF Precision@3:       "
        f"{rrf_p3_mean:.6f}"
    )

    print(
        f"Reranked Precision@3:  "
        f"{reranked_p3_mean:.6f}"
    )

    print(
        f"Precision@3 gain:      "
        f"{precision3_gain:+.6f}"
    )

    print()

    print(
        f"RRF nDCG@5:            "
        f"{rrf_n5_mean:.6f}"
    )

    print(
        f"Reranked nDCG@5:       "
        f"{reranked_n5_mean:.6f}"
    )

    print(
        f"nDCG@5 gain:           "
        f"{ndcg5_gain:+.6f}"
    )

    print()

    print(
        "Validation - question count: PASS"
    )

    print(
        "Validation - RRF candidate alignment: PASS"
    )

    print(
        "Validation - reranked candidate alignment: PASS"
    )

    print(
        "Validation - metric schema: PASS"
    )

    print()
    print(
        "PHASE 7 TASK 4: EVALUATION COMPLETE"
    )
    print(
        f"Output: {OUTPUT_PATH}"
    )

    return output


# ============================================================
# SELF TEST
# ============================================================

def run_self_test() -> None:

    print()
    print("PHASE 7 TASK 4 - SELF TEST")
    print("==========================")

    required = [
        BENCHMARK_SPLITS_PATH,
        SHARED_CORPUS_PATH,
        FROZEN_POOL_PATH,
        RERANKED_PATH,
    ]

    for path in required:

        if not path.exists():
            raise FileNotFoundError(
                f"Required artifact missing: {path}"
            )

        print(
            f"Artifact check: PASS | {path.name}"
        )

    benchmark = load_json(
        BENCHMARK_SPLITS_PATH
    )

    gold_map = build_gold_answer_map(
        get_test_split(benchmark)
    )

    if len(gold_map) != EXPECTED_QUESTIONS:
        raise AssertionError(
            "Unexpected gold-answer count."
        )

    print(
        "Validation - gold answers: PASS"
    )

    corpus = load_json(
        SHARED_CORPUS_PATH
    )

    chunk_map = build_chunk_map(
        corpus
    )

    if len(chunk_map) != 2663:
        raise AssertionError(
            "Unexpected shared corpus size."
        )

    print(
        "Validation - shared corpus: PASS"
    )

    frozen = load_json(
        FROZEN_POOL_PATH
    )

    if len(frozen.get("queries", [])) != 924:
        raise AssertionError(
            "Unexpected frozen query count."
        )

    print(
        "Validation - frozen RRF pool: PASS"
    )

    reranked = load_json(
        RERANKED_PATH
    )

    reranked_map = (
        extract_reranked_query_map(
            reranked
        )
    )

    if len(reranked_map) != 924:
        raise AssertionError(
            "Unexpected reranked query count."
        )

    print(
        "Validation - reranked output: PASS"
    )

    print()
    print(
        "PHASE 7 TASK 4 SELF-TEST: PASS"
    )


# ============================================================
# CLI
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Phase 7 Task 4 - "
            "Evaluate nDCG@5 and Precision@3 "
            "gains."
        )
    )

    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run Task 4 artifact validation.",
    )

    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    run_evaluation()


if __name__ == "__main__":
    main()