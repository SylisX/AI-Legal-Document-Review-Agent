from __future__ import annotations

from dataclasses import dataclass
from typing import Any


# ======================================================================
# PHASE 6 - TASK 1
# RECIPROCAL RANK FUSION
# ======================================================================
#
# Purpose:
#     Combine independently ranked BM25 and dense retrieval results
#     into one hybrid ranking using Reciprocal Rank Fusion (RRF).
#
# Phase 6 Task 1 scope:
#     - Standalone RRF implementation
#     - Configurable RRF constant
#     - Configurable retrieval-method weights
#     - Stable chunk-ID based fusion
#     - Deterministic tie-breaking
#     - Input validation
#     - Standalone validation/demo
#
# NOT included yet:
#     - Full BM25 benchmark evaluation
#     - Full dense benchmark evaluation
#     - Hybrid benchmark evaluation
#     - Parameter tuning
#
# Those belong to later Phase 6 tasks.
# ======================================================================


# ======================================================================
# CONFIGURATION
# ======================================================================

DEFAULT_RRF_K = 60.0

DEFAULT_BM25_WEIGHT = 1.0

DEFAULT_DENSE_WEIGHT = 1.0


# ======================================================================
# DATA STRUCTURE
# ======================================================================


@dataclass(frozen=True)
class RankedResult:
    """
    Normalized representation of one retrieval result.

    chunk_id:
        Stable identity of the retrieved evidence unit.

    rank:
        1-based rank within the originating retrieval system.

    score:
        Original retrieval score.

    metadata:
        Optional metadata associated with the result.
    """

    chunk_id: str
    rank: int
    score: float
    metadata: dict[str, Any]


# ======================================================================
# VALIDATION UTILITIES
# ======================================================================


def _validate_rrf_parameters(
    rrf_k: float,
    bm25_weight: float,
    dense_weight: float,
) -> None:
    """Validate RRF configuration parameters."""

    if not isinstance(rrf_k, (int, float)):
        raise TypeError(
            "rrf_k must be a numeric value."
        )

    if rrf_k <= 0:
        raise ValueError(
            "rrf_k must be greater than 0."
        )

    if not isinstance(
        bm25_weight,
        (int, float),
    ):
        raise TypeError(
            "bm25_weight must be a numeric value."
        )

    if not isinstance(
        dense_weight,
        (int, float),
    ):
        raise TypeError(
            "dense_weight must be a numeric value."
        )

    if bm25_weight < 0:
        raise ValueError(
            "bm25_weight cannot be negative."
        )

    if dense_weight < 0:
        raise ValueError(
            "dense_weight cannot be negative."
        )

    if (
        bm25_weight == 0
        and dense_weight == 0
    ):
        raise ValueError(
            "At least one retrieval-method weight "
            "must be greater than 0."
        )


def _extract_chunk_id(
    result: dict[str, Any],
) -> str:
    """
    Extract a stable chunk ID.

    The RRF implementation intentionally requires an explicit
    chunk identity. It must not silently use list position as
    the identity of an evidence unit.
    """

    chunk_id = result.get("chunk_id")

    if chunk_id is None:
        raise ValueError(
            "Retrieval result is missing 'chunk_id'."
        )

    chunk_id = str(chunk_id).strip()

    if not chunk_id:
        raise ValueError(
            "Retrieval result contains an empty 'chunk_id'."
        )

    return chunk_id


def _extract_rank(
    result: dict[str, Any],
) -> int:
    """Extract and validate a 1-based retrieval rank."""

    rank = result.get("rank")

    if isinstance(rank, bool):
        raise TypeError(
            "Retrieval result rank must be an integer."
        )

    if not isinstance(rank, int):
        raise TypeError(
            "Retrieval result rank must be an integer."
        )

    if rank <= 0:
        raise ValueError(
            "Retrieval result rank must be >= 1."
        )

    return rank


def _extract_score(
    result: dict[str, Any],
) -> float:
    """Extract and validate the original retrieval score."""

    score = result.get(
        "score",
        0.0,
    )

    if isinstance(score, bool):
        raise TypeError(
            "Retrieval result score must be numeric."
        )

    if not isinstance(
        score,
        (int, float),
    ):
        raise TypeError(
            "Retrieval result score must be numeric."
        )

    return float(score)


# ======================================================================
# RESULT NORMALIZATION
# ======================================================================


def normalize_ranked_results(
    results: list[dict[str, Any]],
) -> list[RankedResult]:
    """
    Validate and normalize a ranked retrieval result list.

    Requirements:
        - each result must be a dictionary
        - chunk_id must exist
        - rank must be a positive integer
        - ranks must be unique
        - chunk IDs must be unique
    """

    if not isinstance(
        results,
        list,
    ):
        raise TypeError(
            "Retrieval results must be provided as a list."
        )

    normalized: list[RankedResult] = []

    seen_chunk_ids: set[str] = set()

    seen_ranks: set[int] = set()

    for position, result in enumerate(
        results,
        start=1,
    ):

        if not isinstance(
            result,
            dict,
        ):
            raise TypeError(
                "Every retrieval result must be a dictionary. "
                f"Invalid item at position {position}."
            )

        chunk_id = _extract_chunk_id(
            result
        )

        rank = _extract_rank(
            result
        )

        score = _extract_score(
            result
        )

        if chunk_id in seen_chunk_ids:
            raise ValueError(
                "Duplicate chunk_id detected in one "
                "retrieval ranking: "
                f"{chunk_id}"
            )

        if rank in seen_ranks:
            raise ValueError(
                "Duplicate rank detected in one "
                "retrieval ranking: "
                f"{rank}"
            )

        seen_chunk_ids.add(
            chunk_id
        )

        seen_ranks.add(
            rank
        )

        metadata = dict(result)

        normalized.append(
            RankedResult(
                chunk_id=chunk_id,
                rank=rank,
                score=score,
                metadata=metadata,
            )
        )

    # --------------------------------------------------------------
    # Ensure ranks form a valid 1-based ranking.
    #
    # Example:
    #     [1, 2, 3, 4, 5] -> valid
    #
    #     [1, 2, 4, 5] -> invalid
    # --------------------------------------------------------------

    expected_ranks = set(
        range(
            1,
            len(normalized) + 1,
        )
    )

    actual_ranks = {
        item.rank
        for item in normalized
    }

    if actual_ranks != expected_ranks:
        raise ValueError(
            "Retrieval ranking must contain consecutive "
            "1-based ranks starting from 1. "
            f"Expected: {sorted(expected_ranks)}, "
            f"received: {sorted(actual_ranks)}."
        )

    # --------------------------------------------------------------
    # Sort explicitly by rank.
    # --------------------------------------------------------------

    normalized.sort(
        key=lambda item: item.rank
    )

    return normalized


# ======================================================================
# RRF FUSION
# ======================================================================


def rrf_fuse(
    bm25_results: list[dict[str, Any]],
    dense_results: list[dict[str, Any]],
    *,
    rrf_k: float = DEFAULT_RRF_K,
    bm25_weight: float = DEFAULT_BM25_WEIGHT,
    dense_weight: float = DEFAULT_DENSE_WEIGHT,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """
    Fuse BM25 and dense retrieval rankings using Reciprocal Rank Fusion.

    RRF formula:

        RRF(d) =
            bm25_weight / (rrf_k + rank_bm25(d))
            +
            dense_weight / (rrf_k + rank_dense(d))

    A chunk that appears in only one ranking receives a contribution
    from only that retrieval method.

    Parameters
    ----------
    bm25_results:
        Ranked BM25 results. Each item must contain:
            chunk_id
            rank
            score

    dense_results:
        Ranked dense results. Each item must contain:
            chunk_id
            rank
            score

    rrf_k:
        RRF rank constant.

    bm25_weight:
        Weight applied to BM25 reciprocal-rank contribution.

    dense_weight:
        Weight applied to dense reciprocal-rank contribution.

    top_k:
        Optional number of fused results to return.
        If None, return every fused result.

    Returns
    -------
    list[dict[str, Any]]
        Deterministically ordered fused ranking.
    """

    # --------------------------------------------------------------
    # Validate configuration
    # --------------------------------------------------------------

    _validate_rrf_parameters(
        rrf_k=rrf_k,
        bm25_weight=bm25_weight,
        dense_weight=dense_weight,
    )

    if top_k is not None:

        if isinstance(
            top_k,
            bool,
        ):
            raise TypeError(
                "top_k must be an integer or None."
            )

        if not isinstance(
            top_k,
            int,
        ):
            raise TypeError(
                "top_k must be an integer or None."
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than 0."
            )

    # --------------------------------------------------------------
    # Normalize input rankings
    # --------------------------------------------------------------

    bm25 = normalize_ranked_results(
        bm25_results
    )

    dense = normalize_ranked_results(
        dense_results
    )

    # --------------------------------------------------------------
    # Build contribution maps
    # --------------------------------------------------------------

    fused: dict[
        str,
        dict[str, Any],
    ] = {}

    # --------------------------------------------------------------
    # BM25 contribution
    # --------------------------------------------------------------

    for result in bm25:

        contribution = (
            float(bm25_weight)
            / (
                float(rrf_k)
                + result.rank
            )
        )

        record = fused.setdefault(
            result.chunk_id,
            {
                "chunk_id": result.chunk_id,
                "rrf_score": 0.0,
                "bm25_rank": None,
                "bm25_score": None,
                "dense_rank": None,
                "dense_score": None,
                "metadata": {},
            },
        )

        record["rrf_score"] += (
            contribution
        )

        record["bm25_rank"] = (
            result.rank
        )

        record["bm25_score"] = (
            result.score
        )

        # Preserve metadata from BM25 when available.
        if not record["metadata"]:
            record["metadata"] = dict(
                result.metadata
            )

    # --------------------------------------------------------------
    # Dense contribution
    # --------------------------------------------------------------

    for result in dense:

        contribution = (
            float(dense_weight)
            / (
                float(rrf_k)
                + result.rank
            )
        )

        record = fused.setdefault(
            result.chunk_id,
            {
                "chunk_id": result.chunk_id,
                "rrf_score": 0.0,
                "bm25_rank": None,
                "bm25_score": None,
                "dense_rank": None,
                "dense_score": None,
                "metadata": {},
            },
        )

        record["rrf_score"] += (
            contribution
        )

        record["dense_rank"] = (
            result.rank
        )

        record["dense_score"] = (
            result.score
        )

        # Prefer existing metadata, otherwise use dense metadata.
        if not record["metadata"]:
            record["metadata"] = dict(
                result.metadata
            )

    # --------------------------------------------------------------
    # Deterministic sorting
    #
    # Primary:
    #     descending RRF score
    #
    # Secondary:
    #     best available original rank
    #
    # Tertiary:
    #     chunk ID ascending
    #
    # This prevents unstable ordering when RRF scores are tied.
    # --------------------------------------------------------------

    def sort_key(
        record: dict[str, Any],
    ) -> tuple[
        float,
        int,
        str,
    ]:

        bm25_rank = record.get(
            "bm25_rank"
        )

        dense_rank = record.get(
            "dense_rank"
        )

        available_ranks = [
            rank
            for rank in (
                bm25_rank,
                dense_rank,
            )
            if rank is not None
        ]

        best_rank = (
            min(available_ranks)
            if available_ranks
            else 10**9
        )

        return (
            -float(
                record["rrf_score"]
            ),
            int(best_rank),
            str(
                record["chunk_id"]
            ),
        )

    fused_results = sorted(
        fused.values(),
        key=sort_key,
    )

    # --------------------------------------------------------------
    # Add final hybrid rank
    # --------------------------------------------------------------

    for rank, record in enumerate(
        fused_results,
        start=1,
    ):

        record["rank"] = rank

        record["rrf_k"] = float(
            rrf_k
        )

        record["bm25_weight"] = float(
            bm25_weight
        )

        record["dense_weight"] = float(
            dense_weight
        )

    # --------------------------------------------------------------
    # Limit results
    # --------------------------------------------------------------

    if top_k is not None:
        fused_results = fused_results[
            :top_k
        ]

    return fused_results


# ======================================================================
# DISPLAY UTILITIES
# ======================================================================


def print_ranking(
    title: str,
    results: list[dict[str, Any]],
) -> None:
    """Print a compact retrieval ranking."""

    print()
    print(title)
    print("-" * len(title))

    if not results:
        print("(empty)")
        return

    for result in results:

        chunk_id = result.get(
            "chunk_id"
        )

        rank = result.get(
            "rank"
        )

        score = result.get(
            "score"
        )

        rrf_score = result.get(
            "rrf_score"
        )

        if rrf_score is not None:

            print(
                f"{rank:>2}. "
                f"{chunk_id:<12} "
                f"RRF={rrf_score:.8f} "
                f"BM25-rank={result.get('bm25_rank')} "
                f"Dense-rank={result.get('dense_rank')}"
            )

        else:

            print(
                f"{rank:>2}. "
                f"{chunk_id:<12} "
                f"score={float(score):.6f}"
            )


# ======================================================================
# STANDALONE VALIDATION
# ======================================================================


def run_validation() -> None:
    """
    Run deterministic Phase 6 Task 1 validation.

    The validation intentionally uses synthetic rankings.

    This proves:
        - shared chunks are fused
        - BM25-only chunks are retained
        - dense-only chunks are retained
        - rank contributions are correct
        - configurable parameters work
        - deterministic ordering works
        - invalid inputs are rejected
    """

    print()
    print(
        "PHASE 6 TASK 1 - RRF FUSION"
    )
    print(
        "==========================="
    )

    # --------------------------------------------------------------
    # Synthetic BM25 ranking
    # --------------------------------------------------------------

    bm25_results = [
        {
            "chunk_id": "chunk_A",
            "rank": 1,
            "score": 12.0,
        },
        {
            "chunk_id": "chunk_B",
            "rank": 2,
            "score": 10.0,
        },
        {
            "chunk_id": "chunk_C",
            "rank": 3,
            "score": 8.0,
        },
        {
            "chunk_id": "chunk_D",
            "rank": 4,
            "score": 6.0,
        },
        {
            "chunk_id": "chunk_E",
            "rank": 5,
            "score": 4.0,
        },
    ]

    # --------------------------------------------------------------
    # Synthetic dense ranking
    # --------------------------------------------------------------

    dense_results = [
        {
            "chunk_id": "chunk_C",
            "rank": 1,
            "score": 0.95,
        },
        {
            "chunk_id": "chunk_A",
            "rank": 2,
            "score": 0.91,
        },
        {
            "chunk_id": "chunk_F",
            "rank": 3,
            "score": 0.88,
        },
        {
            "chunk_id": "chunk_B",
            "rank": 4,
            "score": 0.84,
        },
        {
            "chunk_id": "chunk_G",
            "rank": 5,
            "score": 0.80,
        },
    ]

    print()
    print(
        "INPUT RANKINGS"
    )
    print(
        "=============="
    )

    print_ranking(
        "BM25 ranking",
        bm25_results,
    )

    print_ranking(
        "Dense ranking",
        dense_results,
    )

    # --------------------------------------------------------------
    # Default RRF
    # --------------------------------------------------------------

    fused_results = rrf_fuse(
        bm25_results=bm25_results,
        dense_results=dense_results,
        rrf_k=60,
        bm25_weight=1.0,
        dense_weight=1.0,
        top_k=7,
    )

    print_ranking(
        "FUSED RANKING",
        fused_results,
    )

    # --------------------------------------------------------------
    # Validation 1:
    # Every unique chunk must appear exactly once.
    # --------------------------------------------------------------

    expected_chunk_ids = {
        "chunk_A",
        "chunk_B",
        "chunk_C",
        "chunk_D",
        "chunk_E",
        "chunk_F",
        "chunk_G",
    }

    actual_chunk_ids = {
        result["chunk_id"]
        for result in fused_results
    }

    assert (
        actual_chunk_ids
        == expected_chunk_ids
    ), (
        "Fused ranking did not contain "
        "the expected unique chunk IDs."
    )

    assert len(
        fused_results
    ) == len(
        expected_chunk_ids
    ), (
        "Fused ranking contains duplicate "
        "chunk IDs or missing results."
    )

    print()
    print(
        "Validation 1 - unique chunk preservation: PASS"
    )

    # --------------------------------------------------------------
    # Validation 2:
    # Verify shared chunk A RRF score.
    #
    # A:
    #     BM25 rank 1
    #     Dense rank 2
    #
    # Score:
    #     1/(60+1) + 1/(60+2)
    # --------------------------------------------------------------

    chunk_a = next(
        result
        for result in fused_results
        if result["chunk_id"] == "chunk_A"
    )

    expected_a_score = (
        1.0 / (60.0 + 1)
        + 1.0 / (60.0 + 2)
    )

    assert abs(
        chunk_a["rrf_score"]
        - expected_a_score
    ) < 1e-12, (
        "RRF score for chunk_A "
        "is incorrect."
    )

    print(
        "Validation 2 - shared-chunk RRF score: PASS"
    )

    # --------------------------------------------------------------
    # Validation 3:
    # Verify BM25-only chunk D.
    # --------------------------------------------------------------

    chunk_d = next(
        result
        for result in fused_results
        if result["chunk_id"] == "chunk_D"
    )

    expected_d_score = (
        1.0 / (60.0 + 4)
    )

    assert abs(
        chunk_d["rrf_score"]
        - expected_d_score
    ) < 1e-12, (
        "BM25-only RRF score for chunk_D "
        "is incorrect."
    )

    assert (
        chunk_d["bm25_rank"] == 4
    )

    assert (
        chunk_d["dense_rank"] is None
    )

    print(
        "Validation 3 - BM25-only contribution: PASS"
    )

    # --------------------------------------------------------------
    # Validation 4:
    # Verify dense-only chunk F.
    # --------------------------------------------------------------

    chunk_f = next(
        result
        for result in fused_results
        if result["chunk_id"] == "chunk_F"
    )

    expected_f_score = (
        1.0 / (60.0 + 3)
    )

    assert abs(
        chunk_f["rrf_score"]
        - expected_f_score
    ) < 1e-12, (
        "Dense-only RRF score for chunk_F "
        "is incorrect."
    )

    assert (
        chunk_f["bm25_rank"] is None
    )

    assert (
        chunk_f["dense_rank"] == 3
    )

    print(
        "Validation 4 - dense-only contribution: PASS"
    )

    # --------------------------------------------------------------
    # Validation 5:
    # Verify configurable weights.
    # --------------------------------------------------------------

    weighted_results = rrf_fuse(
        bm25_results=bm25_results,
        dense_results=dense_results,
        rrf_k=60,
        bm25_weight=2.0,
        dense_weight=1.0,
        top_k=7,
    )

    weighted_a = next(
        result
        for result in weighted_results
        if result["chunk_id"] == "chunk_A"
    )

    expected_weighted_a = (
        2.0 / (60.0 + 1)
        + 1.0 / (60.0 + 2)
    )

    assert abs(
        weighted_a["rrf_score"]
        - expected_weighted_a
    ) < 1e-12, (
        "Weighted RRF score is incorrect."
    )

    print(
        "Validation 5 - configurable weights: PASS"
    )

    # --------------------------------------------------------------
    # Validation 6:
    # Verify top_k.
    # --------------------------------------------------------------

    top_three = rrf_fuse(
        bm25_results=bm25_results,
        dense_results=dense_results,
        top_k=3,
    )

    assert len(
        top_three
    ) == 3, (
        "top_k was not respected."
    )

    assert [
        result["rank"]
        for result in top_three
    ] == [1, 2, 3], (
        "Final ranks are not sequential."
    )

    print(
        "Validation 6 - top_k limiting: PASS"
    )

    # --------------------------------------------------------------
    # Validation 7:
    # Invalid duplicate chunk IDs must fail.
    # --------------------------------------------------------------

    duplicate_chunk_results = [
        {
            "chunk_id": "chunk_A",
            "rank": 1,
            "score": 1.0,
        },
        {
            "chunk_id": "chunk_A",
            "rank": 2,
            "score": 0.9,
        },
    ]

    try:

        normalize_ranked_results(
            duplicate_chunk_results
        )

    except ValueError:

        print(
            "Validation 7 - duplicate chunk rejection: PASS"
        )

    else:

        raise AssertionError(
            "Duplicate chunk IDs were not rejected."
        )

    # --------------------------------------------------------------
    # Validation 8:
    # Invalid ranks must fail.
    # --------------------------------------------------------------

    invalid_rank_results = [
        {
            "chunk_id": "chunk_A",
            "rank": 1,
            "score": 1.0,
        },
        {
            "chunk_id": "chunk_B",
            "rank": 3,
            "score": 0.9,
        },
    ]

    try:

        normalize_ranked_results(
            invalid_rank_results
        )

    except ValueError:

        print(
            "Validation 8 - invalid rank rejection: PASS"
        )

    else:

        raise AssertionError(
            "Invalid ranking sequence was not rejected."
        )

    # --------------------------------------------------------------
    # Validation 9:
    # Missing chunk ID must fail.
    # --------------------------------------------------------------

    missing_chunk_id_results = [
        {
            "rank": 1,
            "score": 1.0,
        }
    ]

    try:

        normalize_ranked_results(
            missing_chunk_id_results
        )

    except ValueError:

        print(
            "Validation 9 - missing chunk ID rejection: PASS"
        )

    else:

        raise AssertionError(
            "Missing chunk ID was not rejected."
        )

    # --------------------------------------------------------------
    # Validation 10:
    # Invalid RRF parameter must fail.
    # --------------------------------------------------------------

    try:

        rrf_fuse(
            bm25_results=bm25_results,
            dense_results=dense_results,
            rrf_k=0,
        )

    except ValueError:

        print(
            "Validation 10 - invalid RRF parameter rejection: PASS"
        )

    else:

        raise AssertionError(
            "Invalid RRF parameter was not rejected."
        )

    # --------------------------------------------------------------
    # Final status
    # --------------------------------------------------------------

    print()
    print(
        "============================================"
    )
    print(
        "PHASE 6 TASK 1 VALIDATION: PASS"
    )
    print(
        "============================================"
    )
    print()
    print(
        "RRF implementation is functioning correctly."
    )
    print(
        "BM25 and dense rankings can now be fused."
    )
    print()


# ======================================================================
# MAIN
# ======================================================================


def main() -> int:

    try:

        run_validation()

        return 0

    except Exception as exc:

        print()
        print(
            "STATUS: FAIL"
        )
        print(
            f"{type(exc).__name__}: {exc}"
        )
        print()

        return 1


if __name__ == "__main__":
    raise SystemExit(
        main()
    )