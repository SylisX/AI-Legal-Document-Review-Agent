from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# ======================================================================
# PHASE 6 - TASK 2
# HYBRID CANDIDATE POOL
# ======================================================================
#
# Purpose:
#   Generate:
#
#       BM25 top-50
#           +
#       Dense top-50
#           ↓
#       RRF fusion
#           ↓
#       Hybrid top-50
#
# IMPORTANT:
#   BM25 and dense retrieval MUST use the same 2,663 chunk-aligned
#   retrieval corpus.
#
#   The common identity is the deterministic chunk_id.
#
#   Phase 6 dense artifacts:
#
#       dense_benchmark_embeddings_bge_base_en_v1_5.npz
#       dense_benchmark_faiss_bge_base_en_v1_5.index
#       dense_benchmark_index_manifest.json
#
#   The dense FAISS vector position is mapped to a chunk_id through
#   dense_benchmark_index_manifest.json.
#
#   No Phase 5 77-paragraph corpus is used here.
#
# Task 2 does NOT perform benchmark evaluation.
# Task 3 will evaluate BM25 vs Dense vs Hybrid.
#
# ======================================================================


PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ======================================================================
# INPUT FILES
# ======================================================================

BENCHMARK_SPLITS = (
    PROJECT_ROOT
    / "outputs"
    / "benchmark_splits.json"
)

BM25_CORPUS = (
    PROJECT_ROOT
    / "outputs"
    / "bm25_benchmark_corpus.json"
)

DENSE_EMBEDDINGS = (
    PROJECT_ROOT
    / "outputs"
    / "dense_benchmark_embeddings_bge_base_en_v1_5.npz"
)

DENSE_FAISS_INDEX = (
    PROJECT_ROOT
    / "outputs"
    / "dense_benchmark_faiss_bge_base_en_v1_5.index"
)

DENSE_INDEX_MANIFEST = (
    PROJECT_ROOT
    / "outputs"
    / "dense_benchmark_index_manifest.json"
)


DENSE_MODEL = "BAAI/bge-base-en-v1.5"


# ======================================================================
# OUTPUT FILES
# ======================================================================

HYBRID_OUTPUT = (
    PROJECT_ROOT
    / "outputs"
    / "hybrid_candidate_pool.json"
)

HYBRID_PER_QUERY_OUTPUT = (
    PROJECT_ROOT
    / "outputs"
    / "hybrid_candidate_pool_per_query.json"
)


# ======================================================================
# RETRIEVAL CONFIGURATION
# ======================================================================

BM25_TOP_K = 50
DENSE_TOP_K = 50

RRF_K = 60.0

BM25_WEIGHT = 1.0
DENSE_WEIGHT = 1.0

FINAL_HYBRID_TOP_K = 50


# ======================================================================
# IMPORT PROJECT RRF IMPLEMENTATION
# ======================================================================

try:
    from src.retrieval.rrf_fusion import rrf_fuse
except ModuleNotFoundError:
    try:
        from retrieval.rrf_fusion import rrf_fuse
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Could not import src.retrieval.rrf_fusion. "
            "Run this file with:\n\n"
            "python -m src.retrieval.hybrid_candidate_pool"
        ) from exc


# ======================================================================
# JSON UTILITIES
# ======================================================================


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


# ======================================================================
# TEXT NORMALIZATION
# ======================================================================


TOKEN_PATTERN = re.compile(
    r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*"
)


def normalize_text(
    text: Any,
) -> str:
    return re.sub(
        r"\s+",
        " ",
        str(text or ""),
    ).strip()


def tokenize(
    text: str,
) -> list[str]:
    return [
        token.lower()
        for token in TOKEN_PATTERN.findall(text)
    ]


# ======================================================================
# TEST QUESTIONS
# ======================================================================


def get_test_split(
    benchmark: dict[str, Any],
) -> dict[str, Any]:
    splits = benchmark.get("splits")

    if isinstance(splits, dict):
        test_split = splits.get("test")

        if isinstance(test_split, dict):
            return test_split

    if isinstance(
        benchmark.get("test"),
        dict,
    ):
        return benchmark["test"]

    raise ValueError(
        "Could not locate a valid test split in "
        "benchmark_splits.json."
    )


def extract_test_questions(
    test_split: dict[str, Any],
) -> list[dict[str, Any]]:
    candidates = (
        test_split.get("questions")
        or test_split.get("test_questions")
        or test_split.get("items")
        or []
    )

    if not isinstance(
        candidates,
        list,
    ):
        raise ValueError(
            "Test split does not contain a valid question list."
        )

    return [
        question
        for question in candidates
        if isinstance(question, dict)
    ]


def extract_gold_answers(
    test_split: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    answers = test_split.get(
        "ground_truth_answers",
        [],
    )

    if not isinstance(
        answers,
        list,
    ):
        raise ValueError(
            "Test split does not contain a valid "
            "'ground_truth_answers' list."
        )

    gold_map: dict[
        str,
        list[dict[str, Any]],
    ] = {}

    for answer in answers:

        if not isinstance(
            answer,
            dict,
        ):
            continue

        if answer.get(
            "answer_status"
        ) not in (
            None,
            "valid",
        ):
            continue

        question_id = answer.get(
            "question_id"
        )

        if not question_id:
            continue

        gold_map.setdefault(
            str(question_id),
            [],
        ).append(answer)

    return gold_map


def get_question_id(
    question: dict[str, Any],
    index: int,
) -> str:

    value = (
        question.get("question_id")
        or question.get("id")
    )

    if value is None:
        return f"question-{index}"

    return str(value)


def get_question_text(
    question: dict[str, Any],
) -> str:

    query = question.get(
        "question_text"
    )

    if (
        not isinstance(query, str)
        or not query.strip()
    ):
        query = question.get(
            "question",
            "",
        )

    return normalize_text(query)


# ======================================================================
# BM25 CORPUS
# ======================================================================


def load_bm25_corpus() -> list[dict[str, Any]]:
    """
    Load the completed Phase 4 BM25 benchmark corpus.

    This is the canonical 2,663-chunk retrieval corpus used by
    both sparse and dense retrieval in Phase 6.
    """

    data = load_json(
        BM25_CORPUS
    )

    if isinstance(
        data,
        dict,
    ):
        chunks = (
            data.get("chunks")
            or data.get("corpus")
        )

    elif isinstance(
        data,
        list,
    ):
        chunks = data

    else:
        chunks = None

    if not isinstance(
        chunks,
        list,
    ):
        raise ValueError(
            "BM25 benchmark corpus does not contain "
            "a valid chunks/corpus list."
        )

    if not chunks:
        raise ValueError(
            "BM25 benchmark corpus is empty."
        )

    normalized: list[
        dict[str, Any]
    ] = []

    for index, chunk in enumerate(chunks):

        if not isinstance(
            chunk,
            dict,
        ):
            raise ValueError(
                f"BM25 corpus item {index} is not an object."
            )

        chunk_id = chunk.get(
            "chunk_id"
        )

        text = chunk.get(
            "text"
        )

        document_id = chunk.get(
            "document_id"
        )

        if not chunk_id:
            raise ValueError(
                f"BM25 corpus item {index} "
                "is missing chunk_id."
            )

        if not isinstance(
            text,
            str,
        ) or not text.strip():
            raise ValueError(
                f"BM25 corpus item {index} "
                "has empty text."
            )

        if not document_id:
            raise ValueError(
                f"BM25 corpus item {index} "
                "is missing document_id."
            )

        item = dict(chunk)

        item["chunk_id"] = str(
            chunk_id
        )

        item["document_id"] = str(
            document_id
        )

        item["text"] = normalize_text(
            text
        )

        if "document_title" in item:
            item["document_title"] = str(
                item.get(
                    "document_title",
                    "",
                )
            )

        if "paragraph_index" in item:
            try:
                item["paragraph_index"] = int(
                    item["paragraph_index"]
                )
            except (
                TypeError,
                ValueError,
            ):
                raise ValueError(
                    f"Invalid paragraph_index "
                    f"for chunk {chunk_id}."
                )

        normalized.append(
            item
        )

    chunk_ids = [
        item["chunk_id"]
        for item in normalized
    ]

    if len(chunk_ids) != len(
        set(chunk_ids)
    ):
        raise ValueError(
            "Duplicate chunk IDs detected in "
            "BM25 benchmark corpus."
        )

    return normalized


# ======================================================================
# DENSE INDEX / MANIFEST
# ======================================================================


def load_dense_index() -> faiss.Index:
    """
    Load the Phase 6 chunk-aligned FAISS index.
    """

    if not DENSE_FAISS_INDEX.exists():
        raise FileNotFoundError(
            "Phase 6 dense FAISS index not found: "
            f"{DENSE_FAISS_INDEX}"
        )

    index = faiss.read_index(
        str(DENSE_FAISS_INDEX)
    )

    if index.ntotal <= 0:
        raise ValueError(
            "Dense FAISS index contains zero vectors."
        )

    return index


def load_dense_index_manifest() -> dict[str, Any]:
    """
    Load the Phase 6 dense index manifest.

    The manifest preserves the exact vector-position ->
    chunk_id mapping used when the FAISS index was created.
    """

    if not DENSE_INDEX_MANIFEST.exists():
        raise FileNotFoundError(
            "Phase 6 dense index manifest not found: "
            f"{DENSE_INDEX_MANIFEST}"
        )

    manifest = load_json(
        DENSE_INDEX_MANIFEST
    )

    if not isinstance(
        manifest,
        dict,
    ):
        raise ValueError(
            "Dense index manifest must be a JSON object."
        )

    chunk_ids = manifest.get(
        "chunk_ids"
    )

    if not isinstance(
        chunk_ids,
        list,
    ):
        raise ValueError(
            "Dense index manifest does not contain "
            "a valid chunk_ids list."
        )

    if not chunk_ids:
        raise ValueError(
            "Dense index manifest contains no chunk IDs."
        )

    chunk_ids = [
        str(chunk_id)
        for chunk_id in chunk_ids
    ]

    if len(chunk_ids) != len(
        set(chunk_ids)
    ):
        raise ValueError(
            "Duplicate chunk IDs found in "
            "dense index manifest."
        )

    manifest["chunk_ids"] = chunk_ids

    return manifest


def validate_dense_alignment(
    dense_index: faiss.Index,
    dense_manifest: dict[str, Any],
    bm25_chunks: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """
    Validate:

        FAISS vector count
            ==
        manifest chunk-ID count
            ==
        BM25 chunk count

    and verify that every dense chunk ID exists in the
    BM25 corpus.

    Returns a chunk_id -> BM25 metadata lookup.
    """

    dense_chunk_ids = dense_manifest[
        "chunk_ids"
    ]

    if dense_index.ntotal != len(
        dense_chunk_ids
    ):
        raise ValueError(
            "Dense FAISS vector count does not "
            "match dense index manifest chunk count."
        )

    if dense_index.ntotal != len(
        bm25_chunks
    ):
        raise ValueError(
            "Dense FAISS vector count does not "
            "match the 2,663-chunk BM25 corpus."
        )

    bm25_by_id: dict[
        str,
        dict[str, Any],
    ] = {}

    for chunk in bm25_chunks:

        chunk_id = str(
            chunk["chunk_id"]
        )

        if chunk_id in bm25_by_id:
            raise ValueError(
                f"Duplicate BM25 chunk ID: {chunk_id}"
            )

        bm25_by_id[
            chunk_id
        ] = chunk

    dense_id_set = set(
        dense_chunk_ids
    )

    bm25_id_set = set(
        bm25_by_id
    )

    if dense_id_set != bm25_id_set:

        missing_from_bm25 = sorted(
            dense_id_set
            - bm25_id_set
        )

        missing_from_dense = sorted(
            bm25_id_set
            - dense_id_set
        )

        raise ValueError(
            "Dense/BM25 chunk-ID alignment failed.\n"
            f"Missing from BM25: "
            f"{missing_from_bm25[:10]}\n"
            f"Missing from dense index: "
            f"{missing_from_dense[:10]}"
        )

    # Stronger positional validation.
    #
    # The dense index was built from the same ordered chunk list.
    # Therefore every FAISS position should correspond to the
    # same chunk ID at the same position in the BM25 corpus.
    bm25_chunk_ids = [
        str(
            chunk["chunk_id"]
        )
        for chunk in bm25_chunks
    ]

    positional_mismatches = []

    for position, (
        dense_id,
        bm25_id,
    ) in enumerate(
        zip(
            dense_chunk_ids,
            bm25_chunk_ids,
        )
    ):

        if dense_id != bm25_id:
            positional_mismatches.append(
                {
                    "position": position,
                    "dense_chunk_id": dense_id,
                    "bm25_chunk_id": bm25_id,
                }
            )

            if len(
                positional_mismatches
            ) >= 10:
                break

    if positional_mismatches:
        raise ValueError(
            "Dense/BM25 positional chunk alignment failed. "
            "The FAISS index and BM25 corpus contain the same "
            "IDs but in a different order.\n"
            f"Examples: {positional_mismatches}"
        )

    return bm25_by_id


# ======================================================================
# BM25 RETRIEVAL
# ======================================================================


def build_bm25_index(
    chunks: list[dict[str, Any]],
) -> BM25Okapi:

    tokenized_corpus = [
        tokenize(
            chunk["text"]
        )
        for chunk in chunks
    ]

    return BM25Okapi(
        tokenized_corpus
    )


def bm25_retrieve_top50(
    bm25: BM25Okapi,
    chunks: list[dict[str, Any]],
    query: str,
) -> list[dict[str, Any]]:
    """
    Retrieve the top-50 BM25 chunks.

    IMPORTANT:
        No paragraph-level collapsing is performed.

    The chunk_id is the common retrieval identity for Phase 6.
    """

    tokens = tokenize(
        query
    )

    if not tokens:
        return []

    scores = bm25.get_scores(
        tokens
    )

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: (
            -float(scores[index]),
            index,
        ),
    )[
        :BM25_TOP_K
    ]

    results: list[
        dict[str, Any]
    ] = []

    for rank, index in enumerate(
        ranked_indices,
        start=1,
    ):

        chunk = chunks[
            index
        ]

        results.append(
            {
                "chunk_id": str(
                    chunk["chunk_id"]
                ),
                "rank": rank,
                "score": float(
                    scores[index]
                ),
                "document_id": str(
                    chunk.get(
                        "document_id",
                        "",
                    )
                ),
                "document_title": str(
                    chunk.get(
                        "document_title",
                        "",
                    )
                ),
                "paragraph_index": chunk.get(
                    "paragraph_index"
                ),
                "text": chunk["text"],
                "source": "bm25",
                "corpus_index": index,
            }
        )

    return results


# ======================================================================
# DENSE RETRIEVAL
# ======================================================================


def load_dense_model() -> SentenceTransformer:
    return SentenceTransformer(
        DENSE_MODEL
    )


def dense_retrieve_top50(
    model: SentenceTransformer,
    index: faiss.Index,
    dense_chunk_ids: list[str],
    bm25_by_id: dict[str, dict[str, Any]],
    query: str,
) -> list[dict[str, Any]]:
    """
    Retrieve the top-50 dense candidates.

    FAISS returns vector positions.

    The Phase 6 manifest converts:

        vector position -> chunk_id

    The BM25 corpus then provides the common chunk metadata.
    """

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32,
    )

    if query_embedding.ndim != 2:
        raise ValueError(
            "Dense query embedding must be 2-D."
        )

    if query_embedding.shape[1] != index.d:
        raise ValueError(
            "Dense query embedding dimension "
            "does not match FAISS index dimension."
        )

    search_k = min(
        DENSE_TOP_K,
        index.ntotal,
    )

    scores, indices = index.search(
        query_embedding,
        search_k,
    )

    results: list[
        dict[str, Any]
    ] = []

    for rank, (
        score,
        vector_position,
    ) in enumerate(
        zip(
            scores[0],
            indices[0],
        ),
        start=1,
    ):

        vector_position = int(
            vector_position
        )

        if vector_position < 0:
            continue

        if vector_position >= len(
            dense_chunk_ids
        ):
            raise IndexError(
                "FAISS returned vector position "
                f"{vector_position}, but manifest contains "
                f"{len(dense_chunk_ids)} chunk IDs."
            )

        chunk_id = str(
            dense_chunk_ids[
                vector_position
            ]
        )

        if chunk_id not in bm25_by_id:
            raise ValueError(
                "Dense result chunk ID is missing from "
                f"BM25 corpus: {chunk_id}"
            )

        chunk = bm25_by_id[
            chunk_id
        ]

        results.append(
            {
                "chunk_id": chunk_id,
                "rank": rank,
                "score": float(
                    score
                ),
                "document_id": str(
                    chunk.get(
                        "document_id",
                        "",
                    )
                ),
                "document_title": str(
                    chunk.get(
                        "document_title",
                        "",
                    )
                ),
                "paragraph_index": chunk.get(
                    "paragraph_index"
                ),
                "text": chunk["text"],
                "source": "dense",
                "corpus_index": vector_position,
            }
        )

    return results


# ======================================================================
# RRF FUSION
# ======================================================================


def fuse_candidates(
    bm25_results: list[dict[str, Any]],
    dense_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:

    return rrf_fuse(
        bm25_results=bm25_results,
        dense_results=dense_results,
        rrf_k=RRF_K,
        bm25_weight=BM25_WEIGHT,
        dense_weight=DENSE_WEIGHT,
        top_k=FINAL_HYBRID_TOP_K,
    )


# ======================================================================
# VALIDATION
# ======================================================================


def validate_candidate_pool(
    bm25_results: list[dict[str, Any]],
    dense_results: list[dict[str, Any]],
    fused_results: list[dict[str, Any]],
) -> None:

    bm25_ids = [
        result["chunk_id"]
        for result in bm25_results
    ]

    dense_ids = [
        result["chunk_id"]
        for result in dense_results
    ]

    fused_ids = [
        result["chunk_id"]
        for result in fused_results
    ]

    if len(bm25_ids) != len(
        set(bm25_ids)
    ):
        raise AssertionError(
            "Duplicate BM25 chunk IDs detected."
        )

    if len(dense_ids) != len(
        set(dense_ids)
    ):
        raise AssertionError(
            "Duplicate dense chunk IDs detected."
        )

    if len(fused_ids) != len(
        set(fused_ids)
    ):
        raise AssertionError(
            "Duplicate fused chunk IDs detected."
        )

    if len(bm25_results) > BM25_TOP_K:
        raise AssertionError(
            "BM25 candidate pool exceeds top-50."
        )

    if len(dense_results) > DENSE_TOP_K:
        raise AssertionError(
            "Dense candidate pool exceeds top-50."
        )

    if len(fused_results) > FINAL_HYBRID_TOP_K:
        raise AssertionError(
            "Hybrid candidate pool exceeds top-50."
        )

    # Every fused candidate must originate from at least one
    # of the two retrieval systems.
    input_ids = set(
        bm25_ids
    ) | set(
        dense_ids
    )

    if not set(
        fused_ids
    ).issubset(input_ids):
        raise AssertionError(
            "Fused candidate contains an ID that was not "
            "present in either input ranking."
        )


# ======================================================================
# MAIN HYBRID PROCESSING
# ======================================================================


def run_hybrid_candidate_generation() -> dict[str, Any]:

    print()
    print(
        "PHASE 6 TASK 2 - HYBRID CANDIDATE POOL"
    )
    print(
        "======================================"
    )
    print()

    # --------------------------------------------------------------
    # Load benchmark
    # --------------------------------------------------------------

    print(
        "LOADING BENCHMARK"
    )
    print(
        "-----------------"
    )

    benchmark = load_json(
        BENCHMARK_SPLITS
    )

    test_split = get_test_split(
        benchmark
    )

    questions = extract_test_questions(
        test_split
    )

    gold_map = extract_gold_answers(
        test_split
    )

    print(
        f"Test questions found:       "
        f"{len(questions)}"
    )

    print(
        f"Questions with gold answers: "
        f"{len(gold_map)}"
    )

    # --------------------------------------------------------------
    # Select the 924 gold-answer questions
    # --------------------------------------------------------------

    evaluated_questions: list[
        tuple[int, dict[str, Any]]
    ] = []

    for index, question in enumerate(
        questions
    ):

        question_id = get_question_id(
            question,
            index + 1,
        )

        if question_id not in gold_map:
            continue

        query = get_question_text(
            question
        )

        if not query:
            continue

        evaluated_questions.append(
            (
                index + 1,
                question,
            )
        )

    print(
        "Questions selected for hybrid "
        "candidate generation: "
        f"{len(evaluated_questions)}"
    )

    # --------------------------------------------------------------
    # Load canonical 2,663 BM25 chunks
    # --------------------------------------------------------------

    print()
    print(
        "SHARED CHUNK CORPUS"
    )
    print(
        "-------------------"
    )

    bm25_chunks = load_bm25_corpus()

    print(
        f"Shared retrieval chunks: "
        f"{len(bm25_chunks)}"
    )

    if len(bm25_chunks) != 2663:
        raise ValueError(
            "Phase 6 expected 2,663 benchmark chunks, "
            f"but found {len(bm25_chunks)}."
        )

    print(
        "Chunk corpus size: PASS"
    )

    # --------------------------------------------------------------
    # BM25 index
    # --------------------------------------------------------------

    print()
    print(
        "BM25 CORPUS"
    )
    print(
        "-----------"
    )

    bm25 = build_bm25_index(
        bm25_chunks
    )

    print(
        f"BM25 chunks: "
        f"{len(bm25_chunks)}"
    )

    print(
        "BM25 index: PASS"
    )

    # --------------------------------------------------------------
    # Dense Phase 6 artifacts
    # --------------------------------------------------------------

    print()
    print(
        "DENSE PHASE 6 INDEX"
    )
    print(
        "-------------------"
    )

    print(
        f"Embeddings: "
        f"{DENSE_EMBEDDINGS}"
    )

    if not DENSE_EMBEDDINGS.exists():
        raise FileNotFoundError(
            "Phase 6 dense embeddings file not found: "
            f"{DENSE_EMBEDDINGS}"
        )

    dense_data = np.load(
        DENSE_EMBEDDINGS
    )

    if "embeddings" not in dense_data:
        raise ValueError(
            "Phase 6 dense NPZ does not contain "
            "'embeddings'."
        )

    dense_embeddings = np.asarray(
        dense_data["embeddings"],
        dtype=np.float32,
    )

    if dense_embeddings.ndim != 2:
        raise ValueError(
            "Phase 6 dense embeddings must be 2-D."
        )

    print(
        f"Embedding vectors: "
        f"{dense_embeddings.shape[0]}"
    )

    print(
        f"Embedding dimension: "
        f"{dense_embeddings.shape[1]}"
    )

    dense_index = load_dense_index()

    print(
        f"FAISS vectors: "
        f"{dense_index.ntotal}"
    )

    print(
        f"FAISS dimension: "
        f"{dense_index.d}"
    )

    dense_manifest = load_dense_index_manifest()

    dense_chunk_ids = dense_manifest[
        "chunk_ids"
    ]

    print(
        f"Dense manifest chunk IDs: "
        f"{len(dense_chunk_ids)}"
    )

    # --------------------------------------------------------------
    # Dense artifact alignment
    # --------------------------------------------------------------

    if dense_embeddings.shape[0] != len(
        bm25_chunks
    ):
        raise ValueError(
            "Dense embedding count does not match "
            "the 2,663-chunk BM25 corpus."
        )

    if dense_index.ntotal != len(
        dense_embeddings
    ):
        raise ValueError(
            "Dense FAISS vector count does not match "
            "dense embedding count."
        )

    if dense_index.d != dense_embeddings.shape[1]:
        raise ValueError(
            "Dense FAISS dimension does not match "
            "embedding dimension."
        )

    bm25_by_id = validate_dense_alignment(
        dense_index=dense_index,
        dense_manifest=dense_manifest,
        bm25_chunks=bm25_chunks,
    )

    print(
        "Dense embedding alignment: PASS"
    )

    print(
        "Dense FAISS alignment: PASS"
    )

    print(
        "Dense/BM25 chunk-ID alignment: PASS"
    )

    # --------------------------------------------------------------
    # Load model
    # --------------------------------------------------------------

    print()
    print(
        "DENSE MODEL"
    )
    print(
        "-----------"
    )

    print(
        f"Model: {DENSE_MODEL}"
    )

    model = load_dense_model()

    print(
        "Model loading: PASS"
    )

    # --------------------------------------------------------------
    # Process questions
    # --------------------------------------------------------------

    print()
    print(
        "GENERATING HYBRID CANDIDATE POOLS"
    )
    print(
        "---------------------------------"
    )

    per_query: list[
        dict[str, Any]
    ] = []

    for processed_index, (
        question_number,
        question,
    ) in enumerate(
        evaluated_questions,
        start=1,
    ):

        question_id = get_question_id(
            question,
            question_number,
        )

        query = get_question_text(
            question
        )

        # ----------------------------------------------------------
        # BM25 top-50
        # ----------------------------------------------------------

        bm25_results = bm25_retrieve_top50(
            bm25=bm25,
            chunks=bm25_chunks,
            query=query,
        )

        # ----------------------------------------------------------
        # Dense top-50
        # ----------------------------------------------------------

        dense_results = dense_retrieve_top50(
            model=model,
            index=dense_index,
            dense_chunk_ids=dense_chunk_ids,
            bm25_by_id=bm25_by_id,
            query=query,
        )

        # ----------------------------------------------------------
        # Validate input rankings
        # ----------------------------------------------------------

        if len(
            bm25_results
        ) > BM25_TOP_K:
            raise AssertionError(
                "BM25 returned more than 50 candidates."
            )

        if len(
            dense_results
        ) > DENSE_TOP_K:
            raise AssertionError(
                "Dense returned more than 50 candidates."
            )

        bm25_ids = [
            result["chunk_id"]
            for result in bm25_results
        ]

        dense_ids = [
            result["chunk_id"]
            for result in dense_results
        ]

        if len(bm25_ids) != len(
            set(bm25_ids)
        ):
            raise AssertionError(
                f"Duplicate BM25 chunk IDs for "
                f"question {question_id}."
            )

        if len(dense_ids) != len(
            set(dense_ids)
        ):
            raise AssertionError(
                f"Duplicate dense chunk IDs for "
                f"question {question_id}."
            )

        # ----------------------------------------------------------
        # RRF fusion
        # ----------------------------------------------------------

        fused_results = fuse_candidates(
            bm25_results=bm25_results,
            dense_results=dense_results,
        )

        # ----------------------------------------------------------
        # Validate final pool
        # ----------------------------------------------------------

        validate_candidate_pool(
            bm25_results=bm25_results,
            dense_results=dense_results,
            fused_results=fused_results,
        )

        # ----------------------------------------------------------
        # Attach common metadata
        # ----------------------------------------------------------

        for result in fused_results:

            chunk_id = result[
                "chunk_id"
            ]

            metadata = bm25_by_id.get(
                chunk_id
            )

            if metadata is None:
                raise ValueError(
                    "Fused chunk ID missing from "
                    f"shared corpus: {chunk_id}"
                )

            result["document_id"] = str(
                metadata.get(
                    "document_id",
                    "",
                )
            )

            result["document_title"] = str(
                metadata.get(
                    "document_title",
                    "",
                )
            )

            result["paragraph_index"] = (
                metadata.get(
                    "paragraph_index"
                )
            )

            result["text"] = metadata[
                "text"
            ]

        # ----------------------------------------------------------
        # Save per-query record
        # ----------------------------------------------------------

        per_query.append(
            {
                "question_number": (
                    question_number
                ),
                "question_id": (
                    question_id
                ),
                "document_id": question.get(
                    "document_id"
                ),
                "question_text": query,
                "bm25_candidate_count": (
                    len(bm25_results)
                ),
                "dense_candidate_count": (
                    len(dense_results)
                ),
                "hybrid_candidate_count": (
                    len(fused_results)
                ),
                "bm25_candidates": (
                    bm25_results
                ),
                "dense_candidates": (
                    dense_results
                ),
                "hybrid_candidates": (
                    fused_results
                ),
                "gold_answers": gold_map.get(
                    question_id,
                    [],
                ),
            }
        )

        if (
            processed_index % 100 == 0
            or processed_index
            == len(evaluated_questions)
        ):
            print(
                f"Processed: "
                f"{processed_index}/"
                f"{len(evaluated_questions)}"
            )

    # --------------------------------------------------------------
    # Aggregate statistics
    # --------------------------------------------------------------

    total_queries = len(
        per_query
    )

    total_bm25_candidates = sum(
        item[
            "bm25_candidate_count"
        ]
        for item in per_query
    )

    total_dense_candidates = sum(
        item[
            "dense_candidate_count"
        ]
        for item in per_query
    )

    total_hybrid_candidates = sum(
        item[
            "hybrid_candidate_count"
        ]
        for item in per_query
    )

    overlap_values: list[float] = []

    for item in per_query:

        bm25_ids = {
            result["chunk_id"]
            for result in item[
                "bm25_candidates"
            ]
        }

        dense_ids = {
            result["chunk_id"]
            for result in item[
                "dense_candidates"
            ]
        }

        if not bm25_ids:
            overlap_values.append(
                0.0
            )
            continue

        overlap_values.append(
            len(
                bm25_ids
                & dense_ids
            )
            / len(bm25_ids)
        )

    average_overlap = (
        sum(overlap_values)
        / len(overlap_values)
        if overlap_values
        else 0.0
    )

    # --------------------------------------------------------------
    # Save per-query output
    # --------------------------------------------------------------

    save_json(
        HYBRID_PER_QUERY_OUTPUT,
        per_query,
    )

    # --------------------------------------------------------------
    # Save summary output
    # --------------------------------------------------------------

    output = {
        "schema_version": (
            "phase6-task2-hybrid-candidate-pool-v2"
        ),
        "phase": 6,
        "task": 2,
        "task_name": (
            "Merge Top-50 BM25 and Dense "
            "Candidate Pools"
        ),
        "status": "PASS",
        "retrieval_unit": "chunk",
        "shared_corpus_size": len(
            bm25_chunks
        ),
        "retrieval_methods": {
            "bm25": {
                "candidate_k": BM25_TOP_K,
                "weight": BM25_WEIGHT,
            },
            "dense": {
                "candidate_k": DENSE_TOP_K,
                "model": DENSE_MODEL,
                "weight": DENSE_WEIGHT,
            },
            "rrf": {
                "k": RRF_K,
                "final_top_k": FINAL_HYBRID_TOP_K,
            },
        },
        "benchmark": {
            "source": (
                "outputs/benchmark_splits.json"
            ),
            "split": "test",
            "questions_evaluated": (
                total_queries
            ),
            "questions_with_gold_answers": (
                len(gold_map)
            ),
        },
        "corpora": {
            "shared_chunk_corpus": {
                "source": (
                    "outputs/"
                    "bm25_benchmark_corpus.json"
                ),
                "chunks": len(
                    bm25_chunks
                ),
                "candidate_unit": "chunk_id",
            },
            "dense": {
                "embeddings": (
                    "outputs/"
                    "dense_benchmark_embeddings_"
                    "bge_base_en_v1_5.npz"
                ),
                "faiss_index": (
                    "outputs/"
                    "dense_benchmark_faiss_"
                    "bge_base_en_v1_5.index"
                ),
                "index_manifest": (
                    "outputs/"
                    "dense_benchmark_index_manifest.json"
                ),
                "vectors": int(
                    dense_index.ntotal
                ),
                "dimension": int(
                    dense_index.d
                ),
                "candidate_unit": "chunk_id",
            },
        },
        "candidate_pool_statistics": {
            "total_bm25_candidates": (
                total_bm25_candidates
            ),
            "total_dense_candidates": (
                total_dense_candidates
            ),
            "total_hybrid_candidates": (
                total_hybrid_candidates
            ),
            "average_bm25_dense_overlap": (
                average_overlap
            ),
        },
        "outputs": {
            "summary": str(
                HYBRID_OUTPUT.relative_to(
                    PROJECT_ROOT
                )
            ),
            "per_query": str(
                HYBRID_PER_QUERY_OUTPUT.relative_to(
                    PROJECT_ROOT
                )
            ),
        },
    }

    save_json(
        HYBRID_OUTPUT,
        output,
    )

    # --------------------------------------------------------------
    # Final console output
    # --------------------------------------------------------------

    print()
    print(
        "HYBRID CANDIDATE POOL RESULTS"
    )
    print(
        "============================="
    )

    print(
        f"Questions evaluated: "
        f"{total_queries}"
    )

    print(
        f"Shared corpus chunks: "
        f"{len(bm25_chunks)}"
    )

    print(
        f"BM25 candidate K: "
        f"{BM25_TOP_K}"
    )

    print(
        f"Dense candidate K: "
        f"{DENSE_TOP_K}"
    )

    print(
        f"Final hybrid K: "
        f"{FINAL_HYBRID_TOP_K}"
    )

    print(
        f"RRF k: "
        f"{RRF_K:.0f}"
    )

    print(
        f"Average BM25/Dense overlap: "
        f"{average_overlap:.4f}"
    )

    print()
    print(
        "VALIDATION"
    )
    print(
        "----------"
    )

    print(
        "Validation 1 - shared 2,663-chunk corpus: PASS"
    )

    print(
        "Validation 2 - dense FAISS/manifest alignment: PASS"
    )

    print(
        "Validation 3 - dense/BM25 chunk-ID alignment: PASS"
    )

    print(
        "Validation 4 - top-50 BM25 pool: PASS"
    )

    print(
        "Validation 5 - top-50 dense pool: PASS"
    )

    print(
        "Validation 6 - unique chunk IDs: PASS"
    )

    print(
        "Validation 7 - RRF fusion: PASS"
    )

    print()
    print(
        "OUTPUTS"
    )
    print(
        "-------"
    )

    print(
        f"Summary: "
        f"{HYBRID_OUTPUT}"
    )

    print(
        f"Per-query: "
        f"{HYBRID_PER_QUERY_OUTPUT}"
    )

    print()
    print(
        "PHASE 6 TASK 2 VALIDATION: PASS"
    )

    print(
        "BM25 and dense top-50 candidate "
        "pools were generated and fused."
    )

    return output


# ======================================================================
# SELF-TEST
# ======================================================================


def run_self_test() -> None:

    print()
    print(
        "PHASE 6 TASK 2 - SELF TEST"
    )
    print(
        "=========================="
    )

    bm25 = [
        {
            "chunk_id": "doc1::chunk::0",
            "rank": 1,
            "score": 10.0,
        },
        {
            "chunk_id": "doc1::chunk::1",
            "rank": 2,
            "score": 8.0,
        },
        {
            "chunk_id": "doc2::chunk::0",
            "rank": 3,
            "score": 6.0,
        },
    ]

    dense = [
        {
            "chunk_id": "doc2::chunk::0",
            "rank": 1,
            "score": 0.95,
        },
        {
            "chunk_id": "doc1::chunk::0",
            "rank": 2,
            "score": 0.90,
        },
        {
            "chunk_id": "doc3::chunk::0",
            "rank": 3,
            "score": 0.85,
        },
    ]

    fused = rrf_fuse(
        bm25_results=bm25,
        dense_results=dense,
        rrf_k=60,
        bm25_weight=1.0,
        dense_weight=1.0,
        top_k=3,
    )

    assert len(
        fused
    ) == 3

    ids = [
        item["chunk_id"]
        for item in fused
    ]

    assert len(ids) == len(
        set(ids)
    )

    assert (
        fused[0]["rrf_score"]
        >= fused[1]["rrf_score"]
    )

    print(
        "Validation 1 - RRF integration: PASS"
    )

    print(
        "Validation 2 - unique fused IDs: PASS"
    )

    print(
        "Validation 3 - deterministic ordering: PASS"
    )

    print()

    print(
        "PHASE 6 TASK 2 SELF-TEST: PASS"
    )


# ======================================================================
# CLI
# ======================================================================


def build_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        description=(
            "Phase 6 Task 2 - merge top-50 "
            "BM25 and dense candidate pools "
            "using the shared chunk-aligned corpus."
        )
    )

    parser.add_argument(
        "--self-test",
        action="store_true",
        help=(
            "Run the Task 2 RRF integration "
            "self-test."
        ),
    )

    return parser


def main() -> int:

    parser = build_parser()

    args = parser.parse_args()

    try:

        if args.self_test:

            run_self_test()

            return 0

        run_hybrid_candidate_generation()

        return 0

    except Exception as exc:

        print(
            f"ERROR: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(
        main()
    )