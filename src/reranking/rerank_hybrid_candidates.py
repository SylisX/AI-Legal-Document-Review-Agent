from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from src.reranking.cross_encoder_reranker import (
    CrossEncoderReranker,
    MODEL_NAME,
)


# ============================================================================
# CONFIGURATION
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "outputs"

FROZEN_POOL = (
    OUTPUT_DIR / "frozen_hybrid_candidate_pool.json"
)

SHARED_CORPUS = (
    OUTPUT_DIR / "bm25_benchmark_corpus.json"
)

RERANKED_OUTPUT = (
    OUTPUT_DIR / "phase7_task2_reranked_candidates.json"
)

PER_QUERY_OUTPUT = (
    OUTPUT_DIR / "phase7_task2_reranked_per_query.json"
)


TOP_FROZEN_CANDIDATES = 50
TOP_RERANKED_CANDIDATES = 30
TOP_EVIDENCE_CANDIDATES = 5

DEFAULT_BATCH_SIZE = 16

SCHEMA_VERSION = "phase7-task2-cross-encoder-reranking-v1"


# ============================================================================
# JSON HELPERS
# ============================================================================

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
    path: Path,
    data: Any,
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


# ============================================================================
# VALIDATION HELPERS
# ============================================================================

def validate_nonempty_string(
    value: Any,
    field_name: str,
) -> None:
    if not isinstance(value, str):
        raise TypeError(
            f"{field_name} must be a string."
        )

    if not value.strip():
        raise ValueError(
            f"{field_name} cannot be empty."
        )


def validate_candidate_ids(
    candidate_ids: Sequence[str],
    expected_count: int,
    context: str,
) -> None:

    if not isinstance(
        candidate_ids,
        Sequence,
    ):
        raise TypeError(
            f"{context}: candidate IDs must be a sequence."
        )

    if len(candidate_ids) != expected_count:
        raise ValueError(
            f"{context}: expected {expected_count} candidates, "
            f"found {len(candidate_ids)}."
        )

    if any(
        not isinstance(candidate_id, str)
        or not candidate_id.strip()
        for candidate_id in candidate_ids
    ):
        raise ValueError(
            f"{context}: invalid candidate ID detected."
        )

    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError(
            f"{context}: duplicate candidate IDs detected."
        )


# ============================================================================
# CORPUS LOADING
# ============================================================================

def load_shared_corpus(
    path: Path,
) -> Dict[str, Dict[str, Any]]:
    """
    Load the shared Phase 6 retrieval corpus.

    Expected structure:

        {
            "chunks": [
                {
                    "chunk_id": "...",
                    "document_id": "...",
                    "document_title": "...",
                    "paragraph_index": ...,
                    "text": "..."
                }
            ]
        }

    Returns:
        chunk_id -> chunk metadata
    """

    data = load_json(path)

    if not isinstance(data, dict):
        raise ValueError(
            "Shared corpus must contain a top-level JSON object."
        )

    chunks = data.get("chunks")

    if not isinstance(chunks, list):
        raise ValueError(
            "Shared corpus must contain a 'chunks' list."
        )

    if not chunks:
        raise ValueError(
            "Shared corpus contains zero chunks."
        )

    corpus_by_id: Dict[str, Dict[str, Any]] = {}

    for index, chunk in enumerate(chunks):

        if not isinstance(chunk, dict):
            raise ValueError(
                f"Corpus chunk {index} is not a JSON object."
            )

        chunk_id = chunk.get("chunk_id")

        validate_nonempty_string(
            chunk_id,
            f"Corpus chunk {index} chunk_id",
        )

        text = chunk.get("text")

        validate_nonempty_string(
            text,
            f"Corpus chunk {index} text",
        )

        if chunk_id in corpus_by_id:
            raise ValueError(
                f"Duplicate chunk_id in shared corpus: {chunk_id}"
            )

        corpus_by_id[chunk_id] = chunk

    return corpus_by_id


# ============================================================================
# FROZEN POOL LOADING
# ============================================================================

def load_frozen_pool(
    path: Path,
) -> Dict[str, Any]:

    data = load_json(path)

    if not isinstance(data, dict):
        raise ValueError(
            "Frozen candidate pool must contain a top-level object."
        )

    if data.get("status") != "FROZEN":
        raise ValueError(
            "Frozen candidate pool does not have status='FROZEN'."
        )

    freeze_policy = data.get(
        "freeze_policy",
        {},
    )

    if freeze_policy.get(
        "regenerate_retrieval"
    ) is not False:
        raise ValueError(
            "Frozen pool does not prohibit retrieval regeneration."
        )

    if freeze_policy.get(
        "modify_candidate_ids"
    ) is not False:
        raise ValueError(
            "Frozen pool does not prohibit candidate-ID modification."
        )

    if freeze_policy.get(
        "reranker_input"
    ) is not True:
        raise ValueError(
            "Frozen pool is not marked as reranker input."
        )

    return data


# ============================================================================
# FROZEN QUERY EXTRACTION
# ============================================================================

def extract_frozen_queries(
    frozen_data: Dict[str, Any],
) -> List[Dict[str, Any]]:

    queries = frozen_data.get("queries")

    if not isinstance(
        queries,
        list,
    ):
        raise ValueError(
            "Frozen pool must contain a 'queries' list."
        )

    if not queries:
        raise ValueError(
            "Frozen pool contains zero queries."
        )

    return queries


# ============================================================================
# CANDIDATE RESOLUTION
# ============================================================================

def resolve_candidates(
    frozen_query: Dict[str, Any],
    corpus_by_id: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Resolve the exact frozen candidate IDs against the shared corpus.

    The order from the frozen artifact is preserved exactly.
    """

    candidate_ids = frozen_query.get(
        "candidate_chunk_ids"
    )

    if not isinstance(
        candidate_ids,
        list,
    ):
        raise ValueError(
            "Frozen query is missing candidate_chunk_ids."
        )

    validate_candidate_ids(
        candidate_ids,
        TOP_FROZEN_CANDIDATES,
        "Frozen query",
    )

    candidates: List[Dict[str, Any]] = []

    for frozen_rank, chunk_id in enumerate(
        candidate_ids,
        start=1,
    ):

        if chunk_id not in corpus_by_id:
            raise KeyError(
                "Frozen candidate chunk_id was not found "
                f"in shared corpus: {chunk_id}"
            )

        source_chunk = corpus_by_id[chunk_id]

        candidate = dict(source_chunk)

        candidate["frozen_candidate_rank"] = (
            frozen_rank
        )

        candidate["frozen_chunk_id"] = chunk_id

        candidates.append(candidate)

    return candidates


# ============================================================================
# RERANKING
# ============================================================================

def rerank_candidates(
    reranker: CrossEncoderReranker,
    query_text: str,
    candidates: List[Dict[str, Any]],
    batch_size: int,
) -> List[Dict[str, Any]]:
    """
    Score and rerank the exact frozen candidates.

    Sorting:
        1. Cross-encoder score descending.
        2. Original frozen candidate rank ascending as deterministic tie-break.

    No new candidates can enter the ranking.
    """

    validate_nonempty_string(
        query_text,
        "query_text",
    )

    if len(candidates) != TOP_FROZEN_CANDIDATES:
        raise ValueError(
            "Reranker received an unexpected candidate count: "
            f"{len(candidates)}"
        )

    scored = reranker.score_candidates(
        query=query_text,
        candidates=candidates,
        batch_size=batch_size,
    )

    if len(scored) != TOP_FROZEN_CANDIDATES:
        raise RuntimeError(
            "Cross-encoder score count does not match "
            "the frozen candidate count."
        )

    for candidate in scored:

        score = candidate.get(
            "cross_encoder_score"
        )

        if not isinstance(
            score,
            (int, float),
        ):
            raise RuntimeError(
                "Cross-encoder score is not numeric."
            )

        if not math.isfinite(
            float(score)
        ):
            raise RuntimeError(
                "Cross-encoder produced a non-finite score."
            )

    ranked = sorted(
        scored,
        key=lambda candidate: (
            -float(
                candidate[
                    "cross_encoder_score"
                ]
            ),
            int(
                candidate[
                    "frozen_candidate_rank"
                ]
            ),
        ),
    )

    for reranked_rank, candidate in enumerate(
        ranked,
        start=1,
    ):
        candidate[
            "cross_encoder_rank"
        ] = reranked_rank

    return ranked


# ============================================================================
# TOP-5 EVIDENCE SELECTION
# ============================================================================

def select_top_evidence(
    reranked_candidates: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:

    if len(reranked_candidates) != TOP_RERANKED_CANDIDATES:
        raise ValueError(
            "Evidence selection must operate on exactly "
            f"{TOP_RERANKED_CANDIDATES} reranked candidates."
        )

    top_evidence = []

    for evidence_rank, candidate in enumerate(
        reranked_candidates[
            :TOP_EVIDENCE_CANDIDATES
        ],
        start=1,
    ):

        evidence = dict(candidate)

        evidence[
            "evidence_rank"
        ] = evidence_rank

        top_evidence.append(
            evidence
        )

    return top_evidence


# ============================================================================
# SINGLE QUERY PROCESSING
# ============================================================================

def process_query(
    reranker: CrossEncoderReranker,
    frozen_query: Dict[str, Any],
    corpus_by_id: Dict[str, Dict[str, Any]],
    batch_size: int,
) -> Dict[str, Any]:

    question_number = frozen_query.get(
        "question_number"
    )

    question_id = frozen_query.get(
        "question_id"
    )

    document_id = frozen_query.get(
        "document_id"
    )

    question_text = frozen_query.get(
        "question_text"
    )

    validate_nonempty_string(
        question_id,
        "question_id",
    )

    validate_nonempty_string(
        question_text,
        "question_text",
    )

    candidates = resolve_candidates(
        frozen_query,
        corpus_by_id,
    )

    original_ids = [
        candidate[
            "chunk_id"
        ]
        for candidate in candidates
    ]

    reranked = rerank_candidates(
        reranker=reranker,
        query_text=question_text,
        candidates=candidates,
        batch_size=batch_size,
    )

    top_30 = reranked[
        :TOP_RERANKED_CANDIDATES
    ]

    top_5 = select_top_evidence(
        top_30
    )

    top_30_ids = [
        candidate[
            "chunk_id"
        ]
        for candidate in top_30
    ]

    top_5_ids = [
        candidate[
            "chunk_id"
        ]
        for candidate in top_5
    ]

    # ------------------------------------------------------------------
    # Integrity validation
    # ------------------------------------------------------------------

    if len(top_30_ids) != TOP_RERANKED_CANDIDATES:
        raise RuntimeError(
            "Top-30 candidate count is incorrect."
        )

    if len(set(top_30_ids)) != len(top_30_ids):
        raise RuntimeError(
            "Duplicate candidate IDs found in Top-30."
        )

    if len(top_5_ids) != TOP_EVIDENCE_CANDIDATES:
        raise RuntimeError(
            "Top-5 evidence count is incorrect."
        )

    if len(set(top_5_ids)) != len(top_5_ids):
        raise RuntimeError(
            "Duplicate candidate IDs found in Top-5 evidence."
        )

    if not set(top_30_ids).issubset(
        set(original_ids)
    ):
        raise RuntimeError(
            "Top-30 contains a candidate that was not present "
            "in the frozen pool."
        )

    if not set(top_5_ids).issubset(
        set(top_30_ids)
    ):
        raise RuntimeError(
            "Top-5 evidence contains a candidate outside Top-30."
        )

    scores = [
        float(
            candidate[
                "cross_encoder_score"
            ]
        )
        for candidate in top_30
    ]

    for previous, current in zip(
        scores,
        scores[1:],
    ):
        if previous < current:
            raise RuntimeError(
                "Top-30 candidates are not sorted by "
                "descending cross-encoder score."
            )

    return {
        "question_number": question_number,
        "question_id": question_id,
        "document_id": document_id,
        "question_text": question_text,
        "frozen_candidate_count": len(
            candidates
        ),
        "reranked_candidate_count": len(
            top_30
        ),
        "top_evidence_count": len(
            top_5
        ),
        "frozen_candidate_ids": original_ids,
        "reranked_top_30": top_30,
        "top_5_evidence": top_5,
        "status": "PASS",
    }


# ============================================================================
# FULL TASK EXECUTION
# ============================================================================

def run_task(
    device: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> None:

    print()
    print(
        "PHASE 7 TASK 2 - CROSS-ENCODER RERANKING"
    )
    print(
        "========================================"
    )

    if batch_size <= 0:
        raise ValueError(
            "batch_size must be greater than zero."
        )

    # ------------------------------------------------------------------
    # Source artifacts
    # ------------------------------------------------------------------

    print()
    print("SOURCE ARTIFACTS")
    print("----------------")

    if not FROZEN_POOL.exists():
        raise FileNotFoundError(
            f"Frozen pool not found: {FROZEN_POOL}"
        )

    if not SHARED_CORPUS.exists():
        raise FileNotFoundError(
            f"Shared corpus not found: {SHARED_CORPUS}"
        )

    print(
        f"Frozen pool:   {FROZEN_POOL}"
    )

    print(
        f"Shared corpus: {SHARED_CORPUS}"
    )

    frozen_sha256 = sha256_file(
        FROZEN_POOL
    )

    print(
        f"Frozen pool SHA-256: {frozen_sha256}"
    )

    # ------------------------------------------------------------------
    # Load artifacts
    # ------------------------------------------------------------------

    print()
    print("LOADING FROZEN CANDIDATE POOL")
    print("------------------------------")

    frozen_data = load_frozen_pool(
        FROZEN_POOL
    )

    frozen_queries = extract_frozen_queries(
        frozen_data
    )

    expected_questions = frozen_data.get(
        "candidate_pool",
        {},
    ).get(
        "questions"
    )

    if expected_questions is not None:
        if expected_questions != len(
            frozen_queries
        ):
            raise RuntimeError(
                "Frozen metadata question count does not "
                "match actual query count."
            )

    print(
        f"Frozen questions: {len(frozen_queries)}"
    )

    # ------------------------------------------------------------------
    # Load shared corpus
    # ------------------------------------------------------------------

    print()
    print("LOADING SHARED RETRIEVAL CORPUS")
    print("-------------------------------")

    corpus_by_id = load_shared_corpus(
        SHARED_CORPUS
    )

    print(
        f"Shared corpus chunks: {len(corpus_by_id)}"
    )

    # ------------------------------------------------------------------
    # Load cross encoder
    # ------------------------------------------------------------------

    print()
    print("LOADING CROSS-ENCODER")
    print("---------------------")

    reranker = CrossEncoderReranker(
        model_name=MODEL_NAME,
        device=device,
    )

    # ------------------------------------------------------------------
    # Process all queries
    # ------------------------------------------------------------------

    print()
    print("RERANKING FROZEN CANDIDATES")
    print("----------------------------")

    per_query: List[Dict[str, Any]] = []

    total_top_30 = 0
    total_top_5 = 0

    for index, frozen_query in enumerate(
        frozen_queries,
        start=1,
    ):

        result = process_query(
            reranker=reranker,
            frozen_query=frozen_query,
            corpus_by_id=corpus_by_id,
            batch_size=batch_size,
        )

        per_query.append(
            result
        )

        total_top_30 += len(
            result[
                "reranked_top_30"
            ]
        )

        total_top_5 += len(
            result[
                "top_5_evidence"
            ]
        )

        if (
            index % 100 == 0
            or index == len(frozen_queries)
        ):
            print(
                f"Processed: {index}/"
                f"{len(frozen_queries)}"
            )

    # ------------------------------------------------------------------
    # Global validation
    # ------------------------------------------------------------------

    print()
    print("VALIDATION")
    print("----------")

    # Validation 1
    if len(per_query) != len(
        frozen_queries
    ):
        raise RuntimeError(
            "Output query count does not match frozen query count."
        )

    print(
        "Validation 1 - query count: PASS"
    )

    # Validation 2
    if not all(
        item[
            "frozen_candidate_count"
        ] == TOP_FROZEN_CANDIDATES
        for item in per_query
    ):
        raise RuntimeError(
            "Not every query contains exactly 50 frozen candidates."
        )

    print(
        "Validation 2 - 50 frozen candidates per query: PASS"
    )

    # Validation 3
    if not all(
        item[
            "reranked_candidate_count"
        ] == TOP_RERANKED_CANDIDATES
        for item in per_query
    ):
        raise RuntimeError(
            "Not every query contains exactly 30 reranked candidates."
        )

    print(
        "Validation 3 - Top-30 per query: PASS"
    )

    # Validation 4
    if not all(
        item[
            "top_evidence_count"
        ] == TOP_EVIDENCE_CANDIDATES
        for item in per_query
    ):
        raise RuntimeError(
            "Not every query contains exactly 5 evidence candidates."
        )

    print(
        "Validation 4 - Top-5 evidence per query: PASS"
    )

    # Validation 5
    for item in per_query:

        frozen_ids = set(
            item[
                "frozen_candidate_ids"
            ]
        )

        reranked_ids = {
            candidate["chunk_id"]
            for candidate in item[
                "reranked_top_30"
            ]
        }

        evidence_ids = {
            candidate["chunk_id"]
            for candidate in item[
                "top_5_evidence"
            ]
        }

        if not reranked_ids.issubset(
            frozen_ids
        ):
            raise RuntimeError(
                "Reranking introduced candidate IDs "
                "not present in frozen pool."
            )

        if not evidence_ids.issubset(
            reranked_ids
        ):
            raise RuntimeError(
                "Top-5 evidence contains IDs outside Top-30."
            )

    print(
        "Validation 5 - frozen candidate integrity: PASS"
    )

    # Validation 6
    for item in per_query:

        scores = [
            float(
                candidate[
                    "cross_encoder_score"
                ]
            )
            for candidate in item[
                "reranked_top_30"
            ]
        ]

        if any(
            not math.isfinite(score)
            for score in scores
        ):
            raise RuntimeError(
                "Non-finite cross-encoder score detected."
            )

        if any(
            scores[i] < scores[i + 1]
            for i in range(
                len(scores) - 1
            )
        ):
            raise RuntimeError(
                "Cross-encoder scores are not sorted "
                "in descending order."
            )

    print(
        "Validation 6 - descending cross-encoder ranking: PASS"
    )

    # Validation 7
    expected_total_top_30 = (
        len(frozen_queries)
        * TOP_RERANKED_CANDIDATES
    )

    expected_total_top_5 = (
        len(frozen_queries)
        * TOP_EVIDENCE_CANDIDATES
    )

    if total_top_30 != expected_total_top_30:
        raise RuntimeError(
            "Global Top-30 assignment count mismatch."
        )

    if total_top_5 != expected_total_top_5:
        raise RuntimeError(
            "Global Top-5 evidence assignment count mismatch."
        )

    print(
        "Validation 7 - global candidate counts: PASS"
    )

    # ------------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------------

    summary = {
        "schema_version": SCHEMA_VERSION,
        "phase": 7,
        "task": 2,
        "task_name": (
            "Cross-Encoder Reranking of Frozen "
            "Hybrid Candidate Pool"
        ),
        "status": "PASS",
        "model": {
            "name": MODEL_NAME,
            "device": reranker.device,
            "max_length": reranker.max_length,
            "batch_size": batch_size,
        },
        "input": {
            "frozen_pool": str(
                FROZEN_POOL.relative_to(
                    PROJECT_ROOT
                )
            ),
            "shared_corpus": str(
                SHARED_CORPUS.relative_to(
                    PROJECT_ROOT
                )
            ),
            "frozen_pool_sha256": frozen_sha256,
            "questions": len(
                frozen_queries
            ),
            "frozen_candidates_per_question": (
                TOP_FROZEN_CANDIDATES
            ),
            "total_frozen_candidate_assignments": (
                len(frozen_queries)
                * TOP_FROZEN_CANDIDATES
            ),
        },
        "reranking": {
            "input_candidates_per_question": (
                TOP_FROZEN_CANDIDATES
            ),
            "reranked_top_k": (
                TOP_RERANKED_CANDIDATES
            ),
            "evidence_top_k": (
                TOP_EVIDENCE_CANDIDATES
            ),
            "total_top_30_assignments": (
                total_top_30
            ),
            "total_top_5_evidence_assignments": (
                total_top_5
            ),
        },
        "integrity_policy": {
            "retrieval_regenerated": False,
            "candidate_ids_modified": False,
            "candidate_pool_source": (
                "Phase 6 frozen hybrid candidate pool"
            ),
            "ranking_method": (
                "cross_encoder_score_descending"
            ),
            "tie_break": (
                "original_frozen_candidate_rank_ascending"
            ),
        },
        "outputs": {
            "summary": str(
                RERANKED_OUTPUT.relative_to(
                    PROJECT_ROOT
                )
            ),
            "per_query": str(
                PER_QUERY_OUTPUT.relative_to(
                    PROJECT_ROOT
                )
            ),
        },
    }

    save_json(
        PER_QUERY_OUTPUT,
        per_query,
    )

    save_json(
        RERANKED_OUTPUT,
        summary,
    )

    # ------------------------------------------------------------------
    # Final report
    # ------------------------------------------------------------------

    print()
    print(
        "PHASE 7 TASK 2 RESULTS"
    )
    print(
        "======================"
    )

    print(
        f"Questions evaluated:        {len(frozen_queries)}"
    )

    print(
        f"Frozen candidates/query:    "
        f"{TOP_FROZEN_CANDIDATES}"
    )

    print(
        f"Reranked candidates/query:  "
        f"{TOP_RERANKED_CANDIDATES}"
    )

    print(
        f"Evidence candidates/query:  "
        f"{TOP_EVIDENCE_CANDIDATES}"
    )

    print()
    print(
        "OUTPUTS"
    )
    print(
        "-------"
    )

    print(
        f"Summary:   {RERANKED_OUTPUT}"
    )

    print(
        f"Per-query: {PER_QUERY_OUTPUT}"
    )

    print()
    print(
        "========================================"
    )
    print(
        "PHASE 7 TASK 2 VALIDATION: PASS"
    )
    print(
        "========================================"
    )

    print(
        "The frozen Phase 6 candidate pool was "
        "reranked using the Phase 7 cross-encoder."
    )

    print(
        "Top-30 reranked candidates and Top-5 "
        "evidence candidates were persisted."
    )


# ============================================================================
# TASK 2 SELF-TEST
# ============================================================================

def run_self_test() -> None:

    print()
    print(
        "PHASE 7 TASK 2 - SELF TEST"
    )
    print(
        "=========================="
    )

    # ---------------------------------------------------------------
    # Synthetic candidates
    # ---------------------------------------------------------------

    candidates = [
        {
            "chunk_id": f"chunk_{index:02d}",
            "text": f"Candidate clause {index}",
            "frozen_candidate_rank": index,
            "cross_encoder_score": score,
        }
        for index, score in [
            (1, 0.20),
            (2, 0.95),
            (3, 0.50),
            (4, 0.95),
            (5, 0.10),
            (6, 0.80),
            (7, 0.70),
            (8, 0.60),
            (9, 0.40),
            (10, 0.30),
        ]
    ]

    # ---------------------------------------------------------------
    # Validation 1 - deterministic ranking
    # ---------------------------------------------------------------

    ranked = sorted(
        candidates,
        key=lambda candidate: (
            -float(
                candidate[
                    "cross_encoder_score"
                ]
            ),
            int(
                candidate[
                    "frozen_candidate_rank"
                ]
            ),
        ),
    )

    expected_first_two = [
        "chunk_02",
        "chunk_04",
    ]

    actual_first_two = [
        candidate["chunk_id"]
        for candidate in ranked[:2]
    ]

    if actual_first_two != expected_first_two:
        raise AssertionError(
            "Tie-breaking is not deterministic."
        )

    print(
        "Validation 1 - deterministic score ordering: PASS"
    )

    # ---------------------------------------------------------------
    # Validation 2 - Top-30 concept
    # ---------------------------------------------------------------

    top_30 = ranked[: min(
        TOP_RERANKED_CANDIDATES,
        len(ranked),
    )]

    if len(top_30) != len(ranked):
        raise AssertionError(
            "Synthetic Top-30 validation failed."
        )

    print(
        "Validation 2 - Top-30 selection logic: PASS"
    )

    # ---------------------------------------------------------------
    # Validation 3 - Top-5 evidence
    # ---------------------------------------------------------------

    top_5 = top_30[:TOP_EVIDENCE_CANDIDATES]

    if len(top_5) != TOP_EVIDENCE_CANDIDATES:
        raise AssertionError(
            "Top-5 evidence selection failed."
        )

    if not set(
        candidate["chunk_id"]
        for candidate in top_5
    ).issubset(
        set(
            candidate["chunk_id"]
            for candidate in top_30
        )
    ):
        raise AssertionError(
            "Top-5 contains candidate outside Top-30."
        )

    print(
        "Validation 3 - Top-5 evidence subset: PASS"
    )

    # ---------------------------------------------------------------
    # Validation 4 - no new IDs
    # ---------------------------------------------------------------

    original_ids = {
        candidate["chunk_id"]
        for candidate in candidates
    }

    reranked_ids = {
        candidate["chunk_id"]
        for candidate in top_30
    }

    if not reranked_ids.issubset(
        original_ids
    ):
        raise AssertionError(
            "Reranking introduced a new candidate ID."
        )

    print(
        "Validation 4 - no new candidate IDs: PASS"
    )

    print()
    print(
        "======================================"
    )
    print(
        "PHASE 7 TASK 2 SELF-TEST: PASS"
    )
    print(
        "======================================"
    )


# ============================================================================
# CLI
# ============================================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Phase 7 Task 2 - "
            "Cross-Encoder Reranking"
        )
    )

    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run Task 2 validation tests.",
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

    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    run_task(
        device=args.device,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()