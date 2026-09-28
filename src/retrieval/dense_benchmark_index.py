from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any
import argparse

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# ======================================================================
# PHASE 6 - TASK 2
# CHUNK-ALIGNED DENSE BENCHMARK INDEX
# ======================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BM25_CORPUS = (
    PROJECT_ROOT
    / "outputs"
    / "bm25_benchmark_corpus.json"
)

OUTPUT_EMBEDDINGS = (
    PROJECT_ROOT
    / "outputs"
    / "dense_benchmark_embeddings_bge_base_en_v1_5.npz"
)

OUTPUT_INDEX = (
    PROJECT_ROOT
    / "outputs"
    / "dense_benchmark_faiss_bge_base_en_v1_5.index"
)

OUTPUT_MANIFEST = (
    PROJECT_ROOT
    / "outputs"
    / "dense_benchmark_index_manifest.json"
)


MODEL_NAME = "BAAI/bge-base-en-v1.5"


# ======================================================================
# JSON
# ======================================================================


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected JSON object: {path}"
        )

    return data


def save_json(
    path: Path,
    data: dict[str, Any],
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
# TEXT
# ======================================================================


def normalize_text(text: Any) -> str:
    return " ".join(
        str(text).split()
    ).strip()


# ======================================================================
# BENCHMARK CORPUS
# ======================================================================


def load_bm25_chunks() -> list[dict[str, Any]]:
    data = load_json(
        BM25_CORPUS
    )

    chunks = data.get(
        "chunks"
    )

    if not isinstance(
        chunks,
        list,
    ):
        raise ValueError(
            "bm25_benchmark_corpus.json does not "
            "contain a valid 'chunks' list."
        )

    if not chunks:
        raise ValueError(
            "BM25 benchmark corpus is empty."
        )

    normalized_chunks: list[
        dict[str, Any]
    ] = []

    seen_ids: set[str] = set()

    for position, chunk in enumerate(
        chunks
    ):

        if not isinstance(
            chunk,
            dict,
        ):
            raise ValueError(
                f"Invalid chunk at position {position}."
            )

        chunk_id = chunk.get(
            "chunk_id"
        )

        if not chunk_id:
            raise ValueError(
                f"Missing chunk_id at position "
                f"{position}."
            )

        chunk_id = str(
            chunk_id
        )

        if chunk_id in seen_ids:
            raise ValueError(
                f"Duplicate chunk_id detected: "
                f"{chunk_id}"
            )

        seen_ids.add(
            chunk_id
        )

        text = chunk.get(
            "text"
        )

        if not isinstance(
            text,
            str,
        ):
            raise ValueError(
                f"Chunk {chunk_id} does not contain "
                "valid text."
            )

        text = normalize_text(
            text
        )

        if not text:
            raise ValueError(
                f"Chunk {chunk_id} contains empty text."
            )

        normalized_chunks.append(
            {
                "corpus_index": position,
                "chunk_id": chunk_id,
                "document_id": str(
                    chunk.get(
                        "document_id",
                        "",
                    )
                ),
                "paragraph_index": chunk.get(
                    "paragraph_index"
                ),
                "text": text,
            }
        )

    return normalized_chunks


# ======================================================================
# VALIDATION
# ======================================================================


def validate_chunks(
    chunks: list[dict[str, Any]],
) -> None:

    chunk_ids = [
        str(chunk["chunk_id"])
        for chunk in chunks
    ]

    if len(chunk_ids) != len(
        set(chunk_ids)
    ):
        raise AssertionError(
            "Chunk IDs are not unique."
        )

    for expected_index, chunk in enumerate(
        chunks
    ):

        if chunk["corpus_index"] != expected_index:
            raise AssertionError(
                "Corpus index ordering is not deterministic."
            )

        if not chunk["text"]:
            raise AssertionError(
                f"Empty text for chunk "
                f"{chunk['chunk_id']}."
            )


# ======================================================================
# DENSE INDEX
# ======================================================================


def build_dense_index(
    chunks: list[dict[str, Any]],
) -> tuple[
    np.ndarray,
    faiss.IndexFlatIP,
    float,
]:

    model = SentenceTransformer(
        MODEL_NAME
    )

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    print()
    print(
        "COMPUTING CHUNK-ALIGNED DENSE EMBEDDINGS"
    )
    print(
        "----------------------------------------"
    )
    print(
        f"Chunks: {len(texts)}"
    )
    print(
        f"Model:  {MODEL_NAME}"
    )

    start = time.perf_counter()

    embeddings = model.encode(
        texts,
        batch_size=16,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    elapsed = (
        time.perf_counter()
        - start
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    # --------------------------------------------------------------
    # Embedding validation
    # --------------------------------------------------------------

    if embeddings.ndim != 2:
        raise AssertionError(
            "Embeddings must be a 2-D matrix."
        )

    if embeddings.shape[0] != len(
        chunks
    ):
        raise AssertionError(
            "Embedding count does not match "
            "BM25 chunk count."
        )

    if not np.isfinite(
        embeddings
    ).all():
        raise AssertionError(
            "Embeddings contain non-finite values."
        )

    norms = np.linalg.norm(
        embeddings,
        axis=1,
    )

    if not np.allclose(
        norms,
        1.0,
        atol=1e-4,
    ):
        raise AssertionError(
            "Embeddings are not L2 normalized."
        )

    dimension = int(
        embeddings.shape[1]
    )

    # --------------------------------------------------------------
    # FAISS
    # --------------------------------------------------------------

    index = faiss.IndexFlatIP(
        dimension
    )

    index.add(
        embeddings
    )

    if index.ntotal != len(
        chunks
    ):
        raise AssertionError(
            "FAISS vector count does not match "
            "BM25 benchmark corpus size."
        )

    return (
        embeddings,
        index,
        elapsed,
    )


# ======================================================================
# SAVE
# ======================================================================


def save_outputs(
    chunks: list[dict[str, Any]],
    embeddings: np.ndarray,
    index: faiss.IndexFlatIP,
    embedding_seconds: float,
) -> None:

    chunk_ids = np.asarray(
        [
            chunk["chunk_id"]
            for chunk in chunks
        ],
        dtype=str,
    )

    # --------------------------------------------------------------
    # Embeddings
    # --------------------------------------------------------------

    np.savez_compressed(
        OUTPUT_EMBEDDINGS,
        embeddings=embeddings,
        chunk_ids=chunk_ids,
    )

    # --------------------------------------------------------------
    # FAISS
    # --------------------------------------------------------------

    faiss.write_index(
        index,
        str(OUTPUT_INDEX),
    )

    # --------------------------------------------------------------
    # Manifest
    # --------------------------------------------------------------

    manifest = {
        "schema_version": (
            "phase6-task2-dense-benchmark-index-v1"
        ),
        "phase": 6,
        "task": 2,
        "purpose": (
            "Chunk-aligned dense retrieval index "
            "for hybrid BM25 + dense RRF retrieval."
        ),
        "source": (
            "outputs/bm25_benchmark_corpus.json"
        ),
        "retrieval_unit": "chunk",
        "chunk_count": len(
            chunks
        ),
        "embedding_model": MODEL_NAME,
        "embedding_dimension": int(
            embeddings.shape[1]
        ),
        "normalized_embeddings": True,
        "faiss_index_type": (
            "IndexFlatIP"
        ),
        "similarity_metric": (
            "cosine_similarity_via_inner_product"
        ),
        "embedding_seconds": (
            embedding_seconds
        ),
        "chunk_id_alignment": True,
        "chunk_ids": [
            chunk["chunk_id"]
            for chunk in chunks
        ],
        "status": "PASS",
    }

    save_json(
        OUTPUT_MANIFEST,
        manifest,
    )


# ======================================================================
# SELF TEST
# ======================================================================


def self_test() -> int:

    print()
    print(
        "PHASE 6 TASK 2 - DENSE INDEX SELF TEST"
    )
    print(
        "======================================"
    )

    chunks = load_bm25_chunks()

    validate_chunks(
        chunks
    )

    print(
        "Validation 1 - BM25 corpus loaded: PASS"
    )

    print(
        f"Benchmark chunks: {len(chunks)}"
    )

    embeddings, index, elapsed = (
        build_dense_index(
            chunks
        )
    )

    print(
        "Validation 2 - embedding count alignment: PASS"
    )

    if index.ntotal != len(
        chunks
    ):
        raise AssertionError(
            "FAISS count mismatch."
        )

    print(
        "Validation 3 - FAISS vector count alignment: PASS"
    )

    if embeddings.shape[1] != 768:
        raise AssertionError(
            f"Unexpected embedding dimension: "
            f"{embeddings.shape[1]}"
        )

    print(
        "Validation 4 - embedding dimension 768: PASS"
    )

    norms = np.linalg.norm(
        embeddings,
        axis=1,
    )

    if not np.allclose(
        norms,
        1.0,
        atol=1e-4,
    ):
        raise AssertionError(
            "Embeddings are not normalized."
        )

    print(
        "Validation 5 - L2 normalization: PASS"
    )

    save_outputs(
        chunks,
        embeddings,
        index,
        elapsed,
    )

    print(
        "Validation 6 - chunk ID alignment manifest: PASS"
    )

    print()
    print(
        "======================================"
    )
    print(
        "PHASE 6 TASK 2 DENSE INDEX: PASS"
    )
    print(
        "======================================"
    )
    print()

    print(
        f"Embeddings: {OUTPUT_EMBEDDINGS}"
    )
    print(
        f"FAISS index: {OUTPUT_INDEX}"
    )
    print(
        f"Manifest:    {OUTPUT_MANIFEST}"
    )

    return 0


# ======================================================================
# MAIN
# ======================================================================


def main() -> int:

    try:

        parser = argparse.ArgumentParser()

        parser.add_argument(
            "--self-test",
            action="store_true",
            help="Build and validate the chunk-aligned dense index.",
        )

        args = parser.parse_args()

        if args.self_test:
            return self_test()

        chunks = load_bm25_chunks()

        validate_chunks(
            chunks
        )

        print()
        print(
            "PHASE 6 TASK 2 - CHUNK-ALIGNED DENSE INDEX"
        )
        print(
            "==========================================="
        )
        print()

        print(
            f"BM25 benchmark chunks: {len(chunks)}"
        )

        embeddings, index, elapsed = (
            build_dense_index(
                chunks
            )
        )

        save_outputs(
            chunks,
            embeddings,
            index,
            elapsed,
        )

        print()
        print(
            "DENSE INDEX"
        )
        print(
            "-----------"
        )
        print(
            f"Vectors:             {index.ntotal}"
        )
        print(
            f"Dimension:           {index.d}"
        )
        print(
            f"Embedding time:      {elapsed:.4f}s"
        )
        print(
            "Normalization:       PASS"
        )
        print(
            "Chunk alignment:     PASS"
        )
        print(
            "FAISS IndexFlatIP:   PASS"
        )

        print()
        print(
            "STATUS: PASS"
        )
        print()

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