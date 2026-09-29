from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch

from src.reranking.cross_encoder_reranker import (
    CrossEncoderReranker,
    MODEL_NAME,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Immutable Phase 6 frozen candidate pool.
FROZEN_POOL_PATH = (
    OUTPUT_DIR / "frozen_hybrid_candidate_pool.json"
)

# Shared retrieval corpus used only to resolve candidate_chunk_ids
# into clause text. Retrieval is NOT regenerated.
SHARED_CORPUS_PATH = (
    OUTPUT_DIR / "bm25_benchmark_corpus.json"
)

OUTPUT_PATH = (
    OUTPUT_DIR / "phase7_task3_latency_profile.json"
)

TASK_NAME = (
    "Phase 7 Task 3 - Latency and Throughput Profiling"
)

DEFAULT_BATCH_SIZE = 32
DEFAULT_WARMUP_RUNS = 2
DEFAULT_MEASURED_RUNS = 5

EXPECTED_QUERY_COUNT = 924
EXPECTED_CANDIDATES_PER_QUERY = 50
EXPECTED_TOTAL_PAIRS = (
    EXPECTED_QUERY_COUNT
    * EXPECTED_CANDIDATES_PER_QUERY
)


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    """Return the SHA-256 hash of a file."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            block = file.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Frozen Phase 6 candidate pool validation
# ---------------------------------------------------------------------------

def validate_frozen_pool(
    data: Dict[str, Any],
) -> Tuple[int, int]:
    """
    Validate the frozen Phase 6 candidate pool.

    The Phase 6 frozen artifact stores candidate IDs directly
    under each query as 'candidate_chunk_ids'.

    Returns:
        (query_count, total_candidate_assignments)
    """

    if not isinstance(data, dict):
        raise ValueError(
            "Frozen candidate pool must be a JSON object."
        )

    queries = data.get("queries")

    if not isinstance(queries, list):
        raise ValueError(
            "Frozen candidate pool is missing 'queries'."
        )

    if len(queries) == 0:
        raise ValueError(
            "Frozen candidate pool contains no queries."
        )

    total_candidates = 0

    for index, query in enumerate(queries):

        if not isinstance(query, dict):
            raise ValueError(
                f"Query entry {index} must be a dictionary."
            )

        candidate_ids = query.get(
            "candidate_chunk_ids"
        )

        if not isinstance(candidate_ids, list):
            raise ValueError(
                f"Query entry {index} is missing "
                "'candidate_chunk_ids'."
            )

        if len(candidate_ids) != EXPECTED_CANDIDATES_PER_QUERY:
            raise ValueError(
                f"Query {index} contains "
                f"{len(candidate_ids)} candidate IDs "
                f"instead of "
                f"{EXPECTED_CANDIDATES_PER_QUERY}."
            )

        for candidate_position, chunk_id in enumerate(
            candidate_ids
        ):

            if (
                not isinstance(chunk_id, str)
                or not chunk_id.strip()
            ):
                raise ValueError(
                    f"Query {index}, candidate "
                    f"{candidate_position} has an invalid "
                    "candidate chunk ID."
                )

        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError(
                f"Query {index} contains duplicate "
                "candidate chunk IDs."
            )

        total_candidates += len(candidate_ids)

    return len(queries), total_candidates


def load_frozen_pool() -> Tuple[Dict[str, Any], str]:
    """Load and validate the immutable Phase 6 frozen pool."""

    if not FROZEN_POOL_PATH.exists():
        raise FileNotFoundError(
            f"Frozen pool not found: {FROZEN_POOL_PATH}"
        )

    source_hash = sha256_file(
        FROZEN_POOL_PATH
    )

    with FROZEN_POOL_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    validate_frozen_pool(data)

    return data, source_hash


# ---------------------------------------------------------------------------
# Shared corpus validation
# ---------------------------------------------------------------------------

def validate_shared_corpus(
    corpus: Dict[str, Any],
) -> int:
    """
    Validate the shared retrieval corpus.

    The corpus must expose:

        {
            "chunks": [
                {
                    "chunk_id": "...",
                    "text": "..."
                }
            ]
        }

    Returns:
        Number of corpus chunks.
    """

    if not isinstance(corpus, dict):
        raise ValueError(
            "Shared retrieval corpus must be a JSON object."
        )

    chunks = corpus.get("chunks")

    if not isinstance(chunks, list):
        raise ValueError(
            "Shared retrieval corpus is missing 'chunks'."
        )

    if len(chunks) == 0:
        raise ValueError(
            "Shared retrieval corpus contains no chunks."
        )

    seen_ids = set()

    for index, chunk in enumerate(chunks):

        if not isinstance(chunk, dict):
            raise ValueError(
                f"Corpus chunk {index} must be a dictionary."
            )

        chunk_id = chunk.get("chunk_id")
        text = chunk.get("text")

        if (
            not isinstance(chunk_id, str)
            or not chunk_id.strip()
        ):
            raise ValueError(
                f"Corpus chunk {index} contains "
                "an invalid chunk_id."
            )

        if (
            not isinstance(text, str)
            or not text.strip()
        ):
            raise ValueError(
                f"Corpus chunk {index} contains "
                "invalid text."
            )

        if chunk_id in seen_ids:
            raise ValueError(
                f"Duplicate chunk_id found in shared "
                f"corpus: {chunk_id}"
            )

        seen_ids.add(chunk_id)

    return len(chunks)


def load_shared_corpus() -> Tuple[Dict[str, Any], str]:
    """Load and validate the shared retrieval corpus."""

    if not SHARED_CORPUS_PATH.exists():
        raise FileNotFoundError(
            f"Shared retrieval corpus not found: "
            f"{SHARED_CORPUS_PATH}"
        )

    source_hash = sha256_file(
        SHARED_CORPUS_PATH
    )

    with SHARED_CORPUS_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        corpus = json.load(file)

    validate_shared_corpus(corpus)

    return corpus, source_hash


# ---------------------------------------------------------------------------
# Pair extraction
# ---------------------------------------------------------------------------

def extract_pairs(
    data: Dict[str, Any],
    corpus: Dict[str, Any],
) -> List[Tuple[str, str]]:
    """
    Convert the immutable Phase 6 frozen candidate pool into
    query-clause pairs for latency profiling.

    The frozen pool contains only candidate chunk IDs.

    Clause text is resolved from the shared retrieval corpus.

    Retrieval is NOT regenerated.

    Candidate IDs and their frozen order are preserved exactly.

    Returns:
        List of (question_text, clause_text) pairs.
    """

    pairs: List[Tuple[str, str]] = []

    # ---------------------------------------------------------------
    # Build chunk_id -> text lookup.
    # ---------------------------------------------------------------

    corpus_chunks = corpus.get("chunks")

    if not isinstance(corpus_chunks, list):
        raise ValueError(
            "Shared retrieval corpus is missing 'chunks'."
        )

    chunk_lookup: Dict[str, str] = {}

    for index, chunk in enumerate(corpus_chunks):

        if not isinstance(chunk, dict):
            raise ValueError(
                f"Corpus chunk {index} must be a dictionary."
            )

        chunk_id = chunk.get("chunk_id")
        text = chunk.get("text")

        if (
            not isinstance(chunk_id, str)
            or not chunk_id.strip()
        ):
            raise ValueError(
                f"Corpus chunk {index} contains "
                "an invalid chunk_id."
            )

        if (
            not isinstance(text, str)
            or not text.strip()
        ):
            raise ValueError(
                f"Corpus chunk {index} contains "
                "invalid text."
            )

        if chunk_id in chunk_lookup:
            raise ValueError(
                f"Duplicate chunk_id found in shared "
                f"corpus: {chunk_id}"
            )

        chunk_lookup[chunk_id] = text

    # ---------------------------------------------------------------
    # Resolve frozen candidate IDs.
    # ---------------------------------------------------------------

    queries = data.get("queries")

    if not isinstance(queries, list):
        raise ValueError(
            "Frozen pool is missing 'queries'."
        )

    for query_index, query_entry in enumerate(
        queries
    ):

        if not isinstance(query_entry, dict):
            raise ValueError(
                f"Frozen query entry {query_index} "
                "must be a dictionary."
            )

        # IMPORTANT:
        # Phase 6 frozen schema uses question_text,
        # not query.
        query_text = query_entry.get(
            "question_text"
        )

        if (
            not isinstance(query_text, str)
            or not query_text.strip()
        ):
            raise ValueError(
                f"Frozen query entry {query_index} "
                "contains invalid question_text."
            )

        candidate_ids = query_entry.get(
            "candidate_chunk_ids"
        )

        if not isinstance(candidate_ids, list):
            raise ValueError(
                f"Frozen query entry {query_index} "
                "is missing candidate_chunk_ids."
            )

        if len(candidate_ids) != EXPECTED_CANDIDATES_PER_QUERY:
            raise ValueError(
                f"Frozen query entry {query_index} "
                f"contains {len(candidate_ids)} "
                f"candidates instead of "
                f"{EXPECTED_CANDIDATES_PER_QUERY}."
            )

        # -----------------------------------------------------------
        # Preserve frozen candidate order exactly.
        # -----------------------------------------------------------

        for candidate_position, chunk_id in enumerate(
            candidate_ids
        ):

            if (
                not isinstance(chunk_id, str)
                or not chunk_id.strip()
            ):
                raise ValueError(
                    f"Frozen query {query_index}, "
                    f"candidate {candidate_position} "
                    "has an invalid chunk ID."
                )

            if chunk_id not in chunk_lookup:
                raise ValueError(
                    f"Frozen query {query_index}, "
                    f"candidate {candidate_position} "
                    f"references chunk ID '{chunk_id}' "
                    "which is missing from the "
                    "shared retrieval corpus."
                )

            clause_text = chunk_lookup[chunk_id]

            pairs.append(
                (
                    query_text,
                    clause_text,
                )
            )

    return pairs


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

def synchronize_device(
    device: str,
) -> None:
    """
    Synchronize CUDA before/after timing.

    CPU does nothing.
    """

    if device == "cuda":

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested but is not available."
            )

        torch.cuda.synchronize()


def measure_inference(
    reranker: CrossEncoderReranker,
    pairs: Sequence[Tuple[str, str]],
    batch_size: int,
    warmup_runs: int,
    measured_runs: int,
) -> Dict[str, Any]:
    """
    Measure repeated cross-encoder inference.

    The same frozen pair set is used for every run.
    """

    if len(pairs) == 0:
        raise ValueError(
            "No query-clause pairs available for profiling."
        )

    if batch_size <= 0:
        raise ValueError(
            "batch_size must be greater than zero."
        )

    if warmup_runs < 0:
        raise ValueError(
            "warmup_runs cannot be negative."
        )

    if measured_runs <= 0:
        raise ValueError(
            "measured_runs must be greater than zero."
        )

    # ---------------------------------------------------------------
    # Warm-up
    # ---------------------------------------------------------------

    for _ in range(warmup_runs):

        reranker.score_pairs(
            pairs,
            batch_size=batch_size,
        )

    # ---------------------------------------------------------------
    # Measured runs
    # ---------------------------------------------------------------

    timings: List[float] = []

    for _ in range(measured_runs):

        synchronize_device(
            reranker.device
        )

        start = time.perf_counter()

        scores = reranker.score_pairs(
            pairs,
            batch_size=batch_size,
        )

        synchronize_device(
            reranker.device
        )

        elapsed = (
            time.perf_counter()
            - start
        )

        if (
            not math.isfinite(elapsed)
            or elapsed <= 0
        ):
            raise RuntimeError(
                "Invalid measured latency."
            )

        if len(scores) != len(pairs):
            raise RuntimeError(
                "Score count does not match pair count."
            )

        timings.append(elapsed)

    # ---------------------------------------------------------------
    # Statistics
    # ---------------------------------------------------------------

    mean_latency = statistics.mean(
        timings
    )

    median_latency = statistics.median(
        timings
    )

    minimum_latency = min(
        timings
    )

    maximum_latency = max(
        timings
    )

    standard_deviation = (
        statistics.stdev(timings)
        if len(timings) > 1
        else 0.0
    )

    pair_count = len(pairs)

    throughput = (
        pair_count / mean_latency
    )

    mean_ms_per_pair = (
        mean_latency
        * 1000
        / pair_count
    )

    return {
        "warmup_runs": warmup_runs,
        "measured_runs": measured_runs,
        "batch_size": batch_size,
        "pair_count": pair_count,
        "latency_seconds": {
            "mean": mean_latency,
            "median": median_latency,
            "minimum": minimum_latency,
            "maximum": maximum_latency,
            "standard_deviation":
                standard_deviation,
            "individual_runs": timings,
        },
        "latency_ms": {
            "mean":
                mean_latency * 1000,
            "median":
                median_latency * 1000,
            "minimum":
                minimum_latency * 1000,
            "maximum":
                maximum_latency * 1000,
            "standard_deviation":
                standard_deviation * 1000,
        },
        "throughput_pairs_per_second":
            throughput,
        "mean_milliseconds_per_pair":
            mean_ms_per_pair,
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def run_self_test() -> None:

    print()
    print("PHASE 7 TASK 3 - SELF TEST")
    print("==========================")

    # ---------------------------------------------------------------
    # Validation 1 - frozen pool availability
    # ---------------------------------------------------------------

    if not FROZEN_POOL_PATH.exists():
        raise AssertionError(
            "Frozen Phase 6 candidate pool does not exist."
        )

    print(
        "Validation 1 - frozen pool availability: PASS"
    )

    # ---------------------------------------------------------------
    # Validation 2 - frozen pool structure
    # ---------------------------------------------------------------

    data, source_hash = (
        load_frozen_pool()
    )

    query_count, total_assignments = (
        validate_frozen_pool(data)
    )

    if query_count != EXPECTED_QUERY_COUNT:
        raise AssertionError(
            f"Expected {EXPECTED_QUERY_COUNT} "
            f"queries, found {query_count}."
        )

    if total_assignments != EXPECTED_TOTAL_PAIRS:
        raise AssertionError(
            "Frozen candidate assignment count "
            "is incorrect."
        )

    print(
        "Validation 2 - frozen pool structure: PASS"
    )

    # ---------------------------------------------------------------
    # Validation 3 - shared corpus
    # ---------------------------------------------------------------

    corpus, corpus_hash = (
        load_shared_corpus()
    )

    corpus_chunk_count = (
        validate_shared_corpus(corpus)
    )

    if corpus_chunk_count <= 0:
        raise AssertionError(
            "Shared corpus contains no chunks."
        )

    print(
        "Validation 3 - shared corpus structure: PASS"
    )

    # ---------------------------------------------------------------
    # Validation 4 - pair extraction
    # ---------------------------------------------------------------

    pairs = extract_pairs(
        data,
        corpus,
    )

    if len(pairs) != EXPECTED_TOTAL_PAIRS:
        raise AssertionError(
            f"Expected {EXPECTED_TOTAL_PAIRS} "
            f"pairs, found {len(pairs)}."
        )

    for index, pair in enumerate(
        pairs[:10]
    ):

        if (
            not isinstance(pair, tuple)
            or len(pair) != 2
        ):
            raise AssertionError(
                f"Pair {index} has invalid structure."
            )

        query_text, clause_text = pair

        if (
            not isinstance(query_text, str)
            or not query_text.strip()
        ):
            raise AssertionError(
                f"Pair {index} has invalid query text."
            )

        if (
            not isinstance(clause_text, str)
            or not clause_text.strip()
        ):
            raise AssertionError(
                f"Pair {index} has invalid clause text."
            )

    print(
        "Validation 4 - frozen query-clause "
        "pair extraction: PASS"
    )

    # ---------------------------------------------------------------
    # Validation 5 - model initialization
    # ---------------------------------------------------------------

    reranker = CrossEncoderReranker(
        model_name=MODEL_NAME,
        device="cpu",
    )

    print(
        "Validation 5 - cross-encoder initialization: PASS"
    )

    # ---------------------------------------------------------------
    # Validation 6 - small timing execution
    # ---------------------------------------------------------------

    test_pairs = pairs[:4]

    result = measure_inference(
        reranker=reranker,
        pairs=test_pairs,
        batch_size=2,
        warmup_runs=1,
        measured_runs=2,
    )

    if result["pair_count"] != 4:
        raise AssertionError(
            "Self-test pair count is incorrect."
        )

    if (
        result["latency_seconds"]["mean"]
        <= 0
    ):
        raise AssertionError(
            "Mean latency must be positive."
        )

    if (
        result["throughput_pairs_per_second"]
        <= 0
    ):
        raise AssertionError(
            "Throughput must be positive."
        )

    print(
        "Validation 6 - latency measurement: PASS"
    )

    # ---------------------------------------------------------------
    # Validation 7 - result schema
    # ---------------------------------------------------------------

    required_keys = {
        "warmup_runs",
        "measured_runs",
        "batch_size",
        "pair_count",
        "latency_seconds",
        "latency_ms",
        "throughput_pairs_per_second",
        "mean_milliseconds_per_pair",
    }

    if not required_keys.issubset(
        result.keys()
    ):
        raise AssertionError(
            "Latency result is missing "
            "required fields."
        )

    print(
        "Validation 7 - profiling result schema: PASS"
    )

    # ---------------------------------------------------------------
    # Final
    # ---------------------------------------------------------------

    print()
    print("======================================")
    print("PHASE 7 TASK 3 SELF-TEST: PASS")
    print("======================================")
    print()
    print(
        "Latency profiling infrastructure "
        "is functioning correctly."
    )
    print(
        f"Frozen pool SHA-256: {source_hash}"
    )
    print(
        f"Shared corpus SHA-256: {corpus_hash}"
    )


# ---------------------------------------------------------------------------
# Full profiling
# ---------------------------------------------------------------------------

def run_profile(
    device: str | None,
    batch_size: int,
    warmup_runs: int,
    measured_runs: int,
) -> None:

    print()
    print("PHASE 7 TASK 3 - LATENCY PROFILING")
    print("=================================")

    # ---------------------------------------------------------------
    # Source artifacts
    # ---------------------------------------------------------------

    print()
    print("SOURCE ARTIFACTS")
    print("----------------")

    data, frozen_pool_hash = (
        load_frozen_pool()
    )

    corpus, corpus_hash = (
        load_shared_corpus()
    )

    query_count, total_assignments = (
        validate_frozen_pool(data)
    )

    corpus_chunk_count = (
        validate_shared_corpus(corpus)
    )

    pairs = extract_pairs(
        data,
        corpus,
    )

    print(
        f"Frozen pool:       {FROZEN_POOL_PATH}"
    )

    print(
        f"Frozen pool SHA-256: "
        f"{frozen_pool_hash}"
    )

    print(
        f"Shared corpus:     {SHARED_CORPUS_PATH}"
    )

    print(
        f"Shared corpus SHA-256: "
        f"{corpus_hash}"
    )

    print(
        f"Shared corpus chunks: "
        f"{corpus_chunk_count}"
    )

    print(
        f"Questions:          {query_count}"
    )

    print(
        "Candidates/query:   "
        f"{EXPECTED_CANDIDATES_PER_QUERY}"
    )

    print(
        f"Total pairs:        {total_assignments}"
    )

    if len(pairs) != total_assignments:
        raise RuntimeError(
            "Extracted pair count does not match "
            "frozen candidate assignment count."
        )

    # ---------------------------------------------------------------
    # Device
    # ---------------------------------------------------------------

    if device is None:

        device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    print()
    print("EXECUTION CONFIGURATION")
    print("-----------------------")

    print(
        f"Model:        {MODEL_NAME}"
    )

    print(
        f"Device:       {device}"
    )

    print(
        f"Batch size:   {batch_size}"
    )

    print(
        f"Warmup runs:  {warmup_runs}"
    )

    print(
        f"Measured runs:{measured_runs}"
    )

    if device == "cuda":

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested but unavailable."
            )

        print(
            "GPU:          "
            f"{torch.cuda.get_device_name(0)}"
        )

    # ---------------------------------------------------------------
    # Load model
    # ---------------------------------------------------------------

    print()
    print("LOADING CROSS-ENCODER")
    print("---------------------")

    reranker = CrossEncoderReranker(
        model_name=MODEL_NAME,
        device=device,
    )

    # ---------------------------------------------------------------
    # Profile
    # ---------------------------------------------------------------

    print()
    print("RUNNING LATENCY PROFILE")
    print("-----------------------")

    print(
        f"Total query-clause pairs: "
        f"{len(pairs)}"
    )

    print(
        "This uses the frozen Phase 6 "
        "candidate workload exactly as stored."
    )

    result = measure_inference(
        reranker=reranker,
        pairs=pairs,
        batch_size=batch_size,
        warmup_runs=warmup_runs,
        measured_runs=measured_runs,
    )

    # ---------------------------------------------------------------
    # Validation
    # ---------------------------------------------------------------

    print()
    print("VALIDATION")
    print("----------")

    if result["pair_count"] != total_assignments:
        raise RuntimeError(
            "Measured pair count does not match "
            "frozen pool."
        )

    print(
        "Validation 1 - complete frozen workload: PASS"
    )

    if (
        result["latency_seconds"]["mean"]
        <= 0
    ):
        raise RuntimeError(
            "Mean latency is invalid."
        )

    print(
        "Validation 2 - positive latency measurement: PASS"
    )

    if (
        result["throughput_pairs_per_second"]
        <= 0
    ):
        raise RuntimeError(
            "Throughput is invalid."
        )

    print(
        "Validation 3 - positive throughput measurement: PASS"
    )

    if len(
        result["latency_seconds"][
            "individual_runs"
        ]
    ) != measured_runs:

        raise RuntimeError(
            "Measured-run count is incorrect."
        )

    print(
        "Validation 4 - measured-run count: PASS"
    )

    # ---------------------------------------------------------------
    # Results
    # ---------------------------------------------------------------

    print()
    print("PHASE 7 TASK 3 RESULTS")
    print("======================")

    print(
        f"Questions evaluated:       "
        f"{query_count}"
    )

    print(
        f"Candidate pairs evaluated: "
        f"{total_assignments}"
    )

    print(
        f"Mean latency:              "
        f"{result['latency_ms']['mean']:.3f} ms"
    )

    print(
        f"Median latency:            "
        f"{result['latency_ms']['median']:.3f} ms"
    )

    print(
        f"Minimum latency:           "
        f"{result['latency_ms']['minimum']:.3f} ms"
    )

    print(
        f"Maximum latency:           "
        f"{result['latency_ms']['maximum']:.3f} ms"
    )

    print(
        f"Mean time/pair:             "
        f"{result['mean_milliseconds_per_pair']:.6f} ms"
    )

    print(
        f"Throughput:                 "
        f"{result['throughput_pairs_per_second']:.3f} "
        "pairs/sec"
    )

    # ---------------------------------------------------------------
    # Persist result
    # ---------------------------------------------------------------

    output = {
        "task": TASK_NAME,
        "model": MODEL_NAME,
        "device": device,
        "gpu": (
            torch.cuda.get_device_name(0)
            if device == "cuda"
            else None
        ),
        "source": {
            "frozen_pool": str(
                FROZEN_POOL_PATH
            ),
            "frozen_pool_sha256":
                frozen_pool_hash,
            "shared_corpus": str(
                SHARED_CORPUS_PATH
            ),
            "shared_corpus_sha256":
                corpus_hash,
        },
        "workload": {
            "questions": query_count,
            "candidates_per_query":
                EXPECTED_CANDIDATES_PER_QUERY,
            "total_candidate_assignments":
                total_assignments,
            "total_query_clause_pairs":
                len(pairs),
        },
        "configuration": {
            "batch_size": batch_size,
            "warmup_runs": warmup_runs,
            "measured_runs": measured_runs,
        },
        "results": result,
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            output,
            file,
            indent=2,
        )

    print()
    print("OUTPUT")
    print("------")

    print(
        f"Latency profile: {OUTPUT_PATH}"
    )

    print()
    print("========================================")
    print("PHASE 7 TASK 3 VALIDATION: PASS")
    print("========================================")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Phase 7 Task 3 - "
            "Cross-Encoder Latency and "
            "Throughput Profiling"
        )
    )

    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run Task 3 validation tests.",
    )

    parser.add_argument(
        "--device",
        choices=[
            "cpu",
            "cuda",
        ],
        default=None,
        help=(
            "Inference device. "
            "Defaults to CUDA when available, "
            "otherwise CPU."
        ),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=(
            "Cross-encoder inference batch size."
        ),
    )

    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=DEFAULT_WARMUP_RUNS,
        help=(
            "Number of warm-up runs."
        ),
    )

    parser.add_argument(
        "--measured-runs",
        type=int,
        default=DEFAULT_MEASURED_RUNS,
        help=(
            "Number of measured inference runs."
        ),
    )

    args = parser.parse_args(argv)

    if args.self_test:

        run_self_test()

        return

    run_profile(
        device=args.device,
        batch_size=args.batch_size,
        warmup_runs=args.warmup_runs,
        measured_runs=args.measured_runs,
    )


if __name__ == "__main__":
    main()