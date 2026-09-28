from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# ======================================================================
# PHASE 5 - DENSE RETRIEVAL
# ======================================================================

DENSE_MODELS = {
    "bge-base-en-v1.5": "BAAI/bge-base-en-v1.5",
    "all-mpnet-base-v2": "sentence-transformers/all-mpnet-base-v2",
}

PRIMARY_MODEL_KEY = "bge-base-en-v1.5"
PRIMARY_MODEL = DENSE_MODELS[PRIMARY_MODEL_KEY]

TEST_TEXT = (
    "The parties agree that confidential information shall not be "
    "disclosed to any third party."
)


# ----------------------------------------------------------------------
# Phase 5 Task 2 - Embedding files
# ----------------------------------------------------------------------

DEFAULT_EMBEDDINGS = Path(
    "outputs/dense_embeddings_bge_base_en_v1_5.npz"
)

DEFAULT_MANIFEST = Path(
    "outputs/dense_embeddings_bge_base_en_v1_5.json"
)


# ----------------------------------------------------------------------
# Phase 5 Task 3 - FAISS files
# ----------------------------------------------------------------------

DEFAULT_FAISS_INDEX = Path(
    "outputs/dense_faiss_bge_base_en_v1_5.index"
)

DEFAULT_FAISS_MANIFEST = Path(
    "outputs/dense_faiss_bge_base_en_v1_5.json"
)


# ======================================================================
# PHASE 5 TASK 1
# ======================================================================


class DenseModelSelector:
    """
    Phase 5 Task 1 model-selection verification.

    The roadmap specifies two open-source dense embedding candidates:

        1. BAAI/bge-base-en-v1.5
        2. sentence-transformers/all-mpnet-base-v2

    This task verifies that both models:
        - can be loaded,
        - can generate embeddings,
        - produce valid numerical vectors,
        - produce normalized embeddings when requested.

    No retrieval benchmark is performed here.
    """

    def __init__(self) -> None:
        self.models: dict[str, SentenceTransformer] = {}

    def load_model(
        self,
        model_key: str,
        model_name: str,
    ) -> SentenceTransformer:
        """Load one candidate sentence-transformer model."""

        print(f"Loading: {model_name}")

        model = SentenceTransformer(model_name)

        self.models[model_key] = model

        return model

    def verify_model(
        self,
        model_key: str,
        model_name: str,
    ) -> dict[str, Any]:
        """Load and verify one candidate dense model."""

        model = self.load_model(
            model_key=model_key,
            model_name=model_name,
        )

        embedding = model.encode(
            [TEST_TEXT],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        embedding = np.asarray(
            embedding,
            dtype=np.float32,
        )

        if embedding.ndim != 2:
            raise AssertionError(
                f"{model_name}: expected 2-D embedding, "
                f"got shape {embedding.shape}"
            )

        if embedding.shape[0] != 1:
            raise AssertionError(
                f"{model_name}: expected one embedding."
            )

        dimension = int(embedding.shape[1])

        if dimension <= 0:
            raise AssertionError(
                f"{model_name}: invalid embedding dimension."
            )

        if not np.isfinite(embedding).all():
            raise AssertionError(
                f"{model_name}: embedding contains non-finite values."
            )

        norm = float(np.linalg.norm(embedding[0]))

        if not np.isclose(norm, 1.0, atol=1e-4):
            raise AssertionError(
                f"{model_name}: normalized embedding has norm "
                f"{norm:.6f}, expected approximately 1.0."
            )

        return {
            "model_key": model_key,
            "model_name": model_name,
            "loaded": True,
            "embedding_dimension": dimension,
            "normalized": True,
            "embedding_norm": norm,
        }

    def run_task1(self) -> bool:
        """Verify both dense-model candidates."""

        print()
        print("DENSE MODEL SELECTION")
        print("----------------------")
        print("Candidate models:")
        print(
            f"  1. {DENSE_MODELS['bge-base-en-v1.5']}"
        )
        print(
            f"  2. {DENSE_MODELS['all-mpnet-base-v2']}"
        )
        print()

        results: list[dict[str, Any]] = []

        for model_key, model_name in DENSE_MODELS.items():
            print("MODEL VERIFICATION")
            print("------------------")

            result = self.verify_model(
                model_key=model_key,
                model_name=model_name,
            )

            results.append(result)

            print(
                f"Model:       {result['model_name']}"
            )
            print(
                f"Loaded:      {result['loaded']}"
            )
            print(
                f"Dimension:   {result['embedding_dimension']}"
            )
            print(
                f"Normalized:  {result['normalized']}"
            )
            print(
                f"Vector norm: {result['embedding_norm']:.6f}"
            )
            print("Verification: PASS")
            print()

        if len(results) != 2:
            raise AssertionError(
                "Expected exactly two roadmap-specified models."
            )

        print("MODEL SELECTION RESULT")
        print("----------------------")
        print("Candidate 1: BAAI/bge-base-en-v1.5")
        print(
            "Candidate 2: sentence-transformers/all-mpnet-base-v2"
        )
        print()
        print(
            "Both roadmap-specified dense models are available "
            "and successfully generate valid embeddings."
        )
        print()
        print("Task 1 verification: PASS")

        return True


# ======================================================================
# PHASE 5 TASK 2
# ======================================================================


class DenseEmbeddingStore:
    """
    Phase 5 Task 2.

    Loads the selected primary model:

        BAAI/bge-base-en-v1.5

    and generates normalized embeddings for the existing
    chunks_with_ids.json corpus.

    Task 2 persists:
        - dense embeddings (.npz)
        - embedding manifest (.json)
    """

    def __init__(
        self,
        chunk_input: Path = Path("outputs/chunks_with_ids.json"),
        embeddings_output: Path = DEFAULT_EMBEDDINGS,
        manifest_output: Path = DEFAULT_MANIFEST,
    ) -> None:

        self.chunk_input = chunk_input
        self.embeddings_output = embeddings_output
        self.manifest_output = manifest_output

    def load_chunks(self) -> list[dict[str, Any]]:
        """Load existing Phase 2 chunks."""

        if not self.chunk_input.exists():
            raise FileNotFoundError(
                f"Chunk input not found: {self.chunk_input}"
            )

        with self.chunk_input.open(
            "r",
            encoding="utf-8",
        ) as f:
            data = json.load(f)

        if not isinstance(data, dict):
            raise ValueError(
                "Chunk input must contain a JSON object."
            )

        chunks = data.get("chunks")

        if not isinstance(chunks, list):
            raise ValueError(
                "Chunk input does not contain a valid 'chunks' list."
            )

        if not chunks:
            raise ValueError(
                "No chunks found."
            )

        for position, chunk in enumerate(
            chunks,
            start=1,
        ):
            if not isinstance(chunk, dict):
                raise ValueError(
                    f"Chunk {position} is not an object."
                )

            if not chunk.get("chunk_id"):
                raise ValueError(
                    f"Chunk {position} has no chunk_id."
                )

            text = chunk.get("text")

            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Chunk {position} has empty text."
                )

        return chunks

    def generate_embeddings(self) -> bool:
        """Generate and persist BGE embeddings."""

        chunks = self.load_chunks()

        chunk_ids = [
            str(chunk["chunk_id"])
            for chunk in chunks
        ]

        if len(chunk_ids) != len(set(chunk_ids)):
            raise AssertionError(
                "Duplicate chunk IDs detected."
            )

        texts = [
            str(chunk["text"])
            for chunk in chunks
        ]

        print()
        print("PHASE 5 TASK 2 - DENSE EMBEDDINGS")
        print("----------------------------------")
        print(f"Model:       {PRIMARY_MODEL}")
        print(f"Chunks:      {len(chunks)}")
        print("Normalization: L2")
        print()

        print("Loading model...")

        model = SentenceTransformer(
            PRIMARY_MODEL
        )

        print("Model loaded: PASS")
        print()

        print("Generating embeddings...")

        embeddings = model.encode(
            texts,
            batch_size=16,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        if embeddings.ndim != 2:
            raise AssertionError(
                f"Expected 2-D embeddings, got {embeddings.shape}"
            )

        if embeddings.shape[0] != len(chunks):
            raise AssertionError(
                "Embedding count does not match chunk count."
            )

        if not np.isfinite(embeddings).all():
            raise AssertionError(
                "Embeddings contain non-finite values."
            )

        dimension = int(embeddings.shape[1])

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
                "Embeddings are not properly normalized."
            )

        self.embeddings_output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        np.savez_compressed(
            self.embeddings_output,
            embeddings=embeddings,
        )

        manifest = {
            "schema_version": "phase5-task2-v1",
            "task": "Phase 5 - Task 2",
            "embedding_model": PRIMARY_MODEL,
            "model_key": PRIMARY_MODEL_KEY,
            "embedding_dimension": dimension,
            "embedding_count": len(chunks),
            "normalized": True,
            "dtype": "float32",
            "chunk_ids": chunk_ids,
        }

        with self.manifest_output.open(
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                manifest,
                f,
                indent=2,
                ensure_ascii=False,
            )

        # Reload verification.
        reloaded = np.load(
            self.embeddings_output
        )["embeddings"]

        if reloaded.shape != embeddings.shape:
            raise AssertionError(
                "Reloaded embedding matrix shape mismatch."
            )

        if not np.allclose(
            reloaded,
            embeddings,
            atol=1e-6,
        ):
            raise AssertionError(
                "Reloaded embeddings do not match saved embeddings."
            )

        print()
        print("Task 2 embedding generation: PASS")
        print(f"Embedding count: {len(chunks)}")
        print(f"Embedding dimension: {dimension}")
        print("Normalized embeddings: True")
        print(
            f"Embeddings: {self.embeddings_output}"
        )
        print(
            f"Manifest: {self.manifest_output}"
        )
        print("Persistence: PASS")

        return True


# ======================================================================
# PHASE 5 TASK 3
# ======================================================================


class DenseFAISSIndex:
    """
    Phase 5 Task 3.

    Builds a FAISS dense-vector index from the embeddings already
    generated in Phase 5 Task 2.

    IMPORTANT:
        This class DOES NOT regenerate embeddings.

    It consumes:

        outputs/dense_embeddings_bge_base_en_v1_5.npz
        outputs/dense_embeddings_bge_base_en_v1_5.json

    Index design:

        L2-normalized embeddings
                +
        FAISS IndexFlatIP
                =
        cosine similarity via inner product
    """

    def __init__(
        self,
        embeddings_path: Path = DEFAULT_EMBEDDINGS,
        embedding_manifest_path: Path = DEFAULT_MANIFEST,
        index_output: Path = DEFAULT_FAISS_INDEX,
        index_manifest_output: Path = DEFAULT_FAISS_MANIFEST,
    ) -> None:

        self.embeddings_path = embeddings_path
        self.embedding_manifest_path = (
            embedding_manifest_path
        )
        self.index_output = index_output
        self.index_manifest_output = (
            index_manifest_output
        )

        self.embeddings: np.ndarray | None = None
        self.chunk_ids: list[str] = []
        self.index: faiss.IndexFlatIP | None = None

    # ------------------------------------------------------------------
    # Load persisted embeddings
    # ------------------------------------------------------------------

    def load_embeddings(self) -> None:
        """Load Task 2 embeddings without regenerating them."""

        if not self.embeddings_path.exists():
            raise FileNotFoundError(
                "Task 2 embedding file not found: "
                f"{self.embeddings_path}"
            )

        if not self.embedding_manifest_path.exists():
            raise FileNotFoundError(
                "Task 2 embedding manifest not found: "
                f"{self.embedding_manifest_path}"
            )

        print()
        print("LOADING PERSISTED DENSE EMBEDDINGS")
        print("-----------------------------------")
        print(
            f"Embeddings: {self.embeddings_path}"
        )
        print(
            f"Manifest:   {self.embedding_manifest_path}"
        )

        data = np.load(
            self.embeddings_path
        )

        if "embeddings" not in data:
            raise ValueError(
                "NPZ file does not contain 'embeddings'."
            )

        embeddings = np.asarray(
            data["embeddings"],
            dtype=np.float32,
        )

        with self.embedding_manifest_path.open(
            "r",
            encoding="utf-8",
        ) as f:
            manifest = json.load(f)

        if not isinstance(manifest, dict):
            raise ValueError(
                "Embedding manifest must be a JSON object."
            )

        chunk_ids = manifest.get("chunk_ids")

        if not isinstance(chunk_ids, list):
            raise ValueError(
                "Embedding manifest does not contain "
                "a valid chunk_ids list."
            )

        if embeddings.ndim != 2:
            raise ValueError(
                f"Expected 2-D embeddings, got {embeddings.shape}"
            )

        if embeddings.shape[0] != len(chunk_ids):
            raise ValueError(
                "Embedding count does not match manifest "
                "chunk ID count."
            )

        if embeddings.shape[0] == 0:
            raise ValueError(
                "Embedding matrix is empty."
            )

        if not np.isfinite(embeddings).all():
            raise ValueError(
                "Embedding matrix contains non-finite values."
            )

        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError(
                "Duplicate chunk IDs found in embedding manifest."
            )

        self.embeddings = embeddings
        self.chunk_ids = [
            str(chunk_id)
            for chunk_id in chunk_ids
        ]

        print(
            f"Embedding count:    {embeddings.shape[0]}"
        )
        print(
            f"Embedding dimension:{embeddings.shape[1]}"
        )
        print(
            f"Chunk IDs:           {len(self.chunk_ids)}"
        )

        print("Persisted embeddings: PASS")

    # ------------------------------------------------------------------
    # Validate normalized vectors
    # ------------------------------------------------------------------

    def validate_embeddings(self) -> None:
        """Validate vectors before FAISS indexing."""

        if self.embeddings is None:
            raise RuntimeError(
                "Embeddings have not been loaded."
            )

        norms = np.linalg.norm(
            self.embeddings,
            axis=1,
        )

        if not np.allclose(
            norms,
            1.0,
            atol=1e-4,
        ):
            raise AssertionError(
                "Task 2 embeddings are not L2-normalized."
            )

        print()
        print("EMBEDDING VALIDATION")
        print("--------------------")
        print("Normalized embeddings: True")
        print("Finite values:         True")
        print("Dtype:                 float32")
        print("Validation: PASS")

    # ------------------------------------------------------------------
    # Build FAISS index
    # ------------------------------------------------------------------

    def build_index(self) -> None:
        """Build a FAISS IndexFlatIP index."""

        if self.embeddings is None:
            raise RuntimeError(
                "Embeddings have not been loaded."
            )

        dimension = int(
            self.embeddings.shape[1]
        )

        print()
        print("BUILDING FAISS INDEX")
        print("--------------------")
        print(
            "Index type: FAISS IndexFlatIP"
        )
        print(
            "Similarity: cosine similarity "
            "via normalized inner product"
        )
        print(
            f"Dimension:  {dimension}"
        )
        print(
            f"Vectors:    {self.embeddings.shape[0]}"
        )

        index = faiss.IndexFlatIP(
            dimension
        )

        index.add(
            self.embeddings
        )

        if index.ntotal != self.embeddings.shape[0]:
            raise AssertionError(
                "FAISS vector count does not match "
                "embedding count."
            )

        self.index = index

        print(
            f"FAISS vectors indexed: {index.ntotal}"
        )
        print("Index construction: PASS")

    # ------------------------------------------------------------------
    # Persist FAISS index
    # ------------------------------------------------------------------

    def save_index(self) -> None:
        """Persist FAISS index and its manifest."""

        if self.index is None:
            raise RuntimeError(
                "FAISS index has not been built."
            )

        self.index_output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        faiss.write_index(
            self.index,
            str(self.index_output),
        )

        manifest = {
            "schema_version": "phase5-task3-v1",
            "task": "Phase 5 - Task 3",
            "embedding_model": PRIMARY_MODEL,
            "model_key": PRIMARY_MODEL_KEY,
            "embedding_source": str(
                self.embeddings_path
            ),
            "embedding_manifest": str(
                self.embedding_manifest_path
            ),
            "index_type": "FAISS IndexFlatIP",
            "similarity_metric": (
                "cosine_similarity_via_inner_product"
            ),
            "normalized_embeddings_required": True,
            "vector_count": int(
                self.index.ntotal
            ),
            "embedding_dimension": int(
                self.index.d
            ),
            "chunk_ids": self.chunk_ids,
        }

        with self.index_manifest_output.open(
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                manifest,
                f,
                indent=2,
                ensure_ascii=False,
            )

        print()
        print("PERSISTENCE")
        print("-----------")
        print(
            f"FAISS index: "
            f"{self.index_output}"
        )
        print(
            f"Manifest:    "
            f"{self.index_manifest_output}"
        )
        print("Persistence: PASS")

    # ------------------------------------------------------------------
    # Reload verification
    # ------------------------------------------------------------------

    def verify_reload(self) -> None:
        """Reload the persisted FAISS index and verify integrity."""

        if not self.index_output.exists():
            raise FileNotFoundError(
                "Persisted FAISS index was not created."
            )

        print()
        print("PERSISTED INDEX INTEGRITY")
        print("-------------------------")

        reloaded = faiss.read_index(
            str(self.index_output)
        )

        if self.embeddings is None:
            raise RuntimeError(
                "Embeddings have not been loaded."
            )

        if reloaded.ntotal != self.embeddings.shape[0]:
            raise AssertionError(
                "Reloaded FAISS vector count mismatch."
            )

        if reloaded.d != self.embeddings.shape[1]:
            raise AssertionError(
                "Reloaded FAISS dimension mismatch."
            )

        if reloaded.ntotal != len(
            self.chunk_ids
        ):
            raise AssertionError(
                "FAISS vector count does not match "
                "chunk ID count."
            )

        print(
            f"Reloaded vectors:    {reloaded.ntotal}"
        )
        print(
            f"Reloaded dimension:  {reloaded.d}"
        )
        print(
            f"Chunk IDs preserved: {len(self.chunk_ids)}"
        )
        print("Reload verification: PASS")

    # ------------------------------------------------------------------
    # Task 3
    # ------------------------------------------------------------------

    def run_task3(self) -> bool:
        """Execute complete Phase 5 Task 3."""

        print()
        print("PHASE 5 TASK 3 - FAISS DENSE INDEX")
        print("----------------------------------")
        print(
            f"Embedding model: {PRIMARY_MODEL}"
        )
        print(
            "Embedding source: persisted Task 2 output"
        )
        print()

        self.load_embeddings()

        self.validate_embeddings()

        self.build_index()

        self.save_index()

        self.verify_reload()

        print()
        print("TASK 3 RESULT")
        print("-------------")
        print(
            "FAISS dense index construction: PASS"
        )
        print(
            "Persisted index integrity: PASS"
        )
        print(
            "Chunk ID mapping integrity: PASS"
        )
        print("Task 3: PASS")

        return True


# ======================================================================
# CLI
# ======================================================================


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 5 dense retrieval components."
        )
    )

    parser.add_argument(
        "--task1-model-selection",
        action="store_true",
        help="Verify roadmap dense-model candidates.",
    )

    parser.add_argument(
        "--task2-embeddings",
        action="store_true",
        help="Generate and persist BGE embeddings.",
    )

    parser.add_argument(
        "--task3-faiss",
        action="store_true",
        help="Build and persist the FAISS dense index.",
    )

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if not any(
        [
            args.task1_model_selection,
            args.task2_embeddings,
            args.task3_faiss,
        ]
    ):
        parser.print_help()
        return 0

    try:

        # --------------------------------------------------------------
        # Task 1
        # --------------------------------------------------------------

        if args.task1_model_selection:
            selector = DenseModelSelector()
            selector.run_task1()

        # --------------------------------------------------------------
        # Task 2
        # --------------------------------------------------------------

        if args.task2_embeddings:
            store = DenseEmbeddingStore()
            store.generate_embeddings()

        # --------------------------------------------------------------
        # Task 3
        # --------------------------------------------------------------

        if args.task3_faiss:
            faiss_index = DenseFAISSIndex()
            faiss_index.run_task3()

        return 0

    except Exception as exc:
        print(
            f"ERROR: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())