from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# ======================================================================
# PHASE 5 - TASK 4
# STANDALONE DENSE RETRIEVAL EVALUATION
# ======================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BENCHMARK_SPLITS = (
    PROJECT_ROOT / "outputs" / "benchmark_splits.json"
)

CUAD_PARSED = (
    PROJECT_ROOT / "outputs" / "cuad_parsed.json"
)

OUTPUT_RESULTS = (
    PROJECT_ROOT / "outputs" / "dense_baseline_evaluation.json"
)

OUTPUT_PER_QUERY = (
    PROJECT_ROOT / "outputs" / "dense_baseline_per_query.json"
)

OUTPUT_CORPUS = (
    PROJECT_ROOT / "outputs" / "dense_benchmark_corpus.json"
)


# ----------------------------------------------------------------------
# Dense retrieval configuration
# ----------------------------------------------------------------------

MODEL_NAME = "BAAI/bge-base-en-v1.5"

TOP_K_VALUES = (5, 10)

MAX_RETRIEVAL_K = max(TOP_K_VALUES)


# ======================================================================
# JSON UTILITIES
# ======================================================================


def load_json(path: Path) -> dict[str, Any]:
    """Load and validate a JSON object."""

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
            f"Expected JSON object in: {path}"
        )

    return data


def save_json(
    path: Path,
    data: Any,
) -> None:
    """Save JSON with deterministic readable formatting."""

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


def normalize_text(text: str) -> str:
    """Normalize whitespace while preserving textual content."""

    return " ".join(
        str(text).split()
    ).strip()


# ======================================================================
# BENCHMARK SPLIT
# ======================================================================


def get_test_split(
    benchmark: dict[str, Any],
) -> dict[str, Any]:
    """Load the frozen CUAD test split."""

    splits = benchmark.get("splits")

    if not isinstance(splits, dict):
        raise ValueError(
            "benchmark_splits.json does not contain "
            "a valid 'splits' object."
        )

    test_split = splits.get("test")

    if not isinstance(test_split, dict):
        raise ValueError(
            "benchmark_splits.json does not contain "
            "a valid test split."
        )

    return test_split


def get_test_document_ids(
    test_split: dict[str, Any],
) -> set[str]:
    """Extract frozen test document IDs."""

    documents = test_split.get("documents")

    if not isinstance(documents, list):
        raise ValueError(
            "Test split does not contain a valid "
            "'documents' list."
        )

    document_ids: set[str] = set()

    for document in documents:

        if not isinstance(
            document,
            dict,
        ):
            continue

        document_id = document.get(
            "document_id"
        )

        if document_id:
            document_ids.add(
                str(document_id)
            )

    if not document_ids:
        raise ValueError(
            "No test document IDs found."
        )

    return document_ids


# ======================================================================
# TEST CORPUS
# ======================================================================


def build_test_corpus(
    cuad_data: dict[str, Any],
    test_document_ids: set[str],
) -> list[dict[str, Any]]:
    """
    Build the dense retrieval corpus from only the frozen
    CUAD test documents.

    Each CUAD paragraph is treated as one dense retrieval unit.
    """

    contracts = cuad_data.get(
        "contracts"
    )

    if not isinstance(
        contracts,
        list,
    ):
        raise ValueError(
            "cuad_parsed.json does not contain "
            "a valid contracts list."
        )

    corpus: list[dict[str, Any]] = []

    for contract in contracts:

        if not isinstance(
            contract,
            dict,
        ):
            continue

        document_id = str(
            contract.get(
                "document_id"
            )
            or contract.get(
                "contract_id"
            )
            or ""
        )

        if not document_id:
            continue

        if document_id not in test_document_ids:
            continue

        document_title = str(
            contract.get(
                "title",
                "",
            )
        )

        paragraphs = contract.get(
            "paragraphs"
        )

        if not isinstance(
            paragraphs,
            list,
        ):
            continue

        for paragraph in paragraphs:

            if not isinstance(
                paragraph,
                dict,
            ):
                continue

            paragraph_index = paragraph.get(
                "paragraph_index"
            )

            context = paragraph.get(
                "context"
            )

            if not isinstance(
                context,
                str,
            ):
                continue

            text = normalize_text(
                context
            )

            if not text:
                continue

            if paragraph_index is None:
                continue

            corpus.append(
                {
                    "corpus_index": len(corpus),
                    "document_id": document_id,
                    "document_title": document_title,
                    "paragraph_index": int(
                        paragraph_index
                    ),
                    "text": text,
                }
            )

    if not corpus:
        raise ValueError(
            "No dense benchmark corpus paragraphs "
            "were constructed."
        )

    return corpus


# ======================================================================
# GOLD ANSWERS
# ======================================================================


def build_gold_map(
    test_split: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """
    Build:

        question_id
            ->
        list of valid gold answer locations
    """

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
        ) != "valid":
            continue

        question_id = answer.get(
            "question_id"
        )

        document_id = answer.get(
            "document_id"
        )

        paragraph_index = answer.get(
            "paragraph_index"
        )

        if (
            question_id is None
            or document_id is None
            or paragraph_index is None
        ):
            continue

        record = {
            "answer_id": answer.get(
                "answer_id"
            ),
            "document_id": str(
                document_id
            ),
            "paragraph_index": int(
                paragraph_index
            ),
            "text": answer.get(
                "text"
            ),
        }

        gold_map.setdefault(
            str(question_id),
            [],
        ).append(
            record
        )

    return gold_map


# ======================================================================
# RELEVANCE
# ======================================================================


def get_relevant_corpus_indices(
    corpus: list[dict[str, Any]],
    gold_answers: list[dict[str, Any]],
) -> set[int]:
    """
    Identify corpus paragraphs containing gold evidence.

    Relevance is determined using:

        document_id
        +
        paragraph_index

    This preserves the same paragraph-level evidence definition
    used by the dense evaluator design.
    """

    gold_locations = {
        (
            answer["document_id"],
            int(answer["paragraph_index"]),
        )
        for answer in gold_answers
    }

    relevant: set[int] = set()

    for item in corpus:

        location = (
            str(item["document_id"]),
            int(item["paragraph_index"]),
        )

        if location in gold_locations:
            relevant.add(
                int(item["corpus_index"])
            )

    return relevant


# ======================================================================
# METRICS
# ======================================================================


def recall_at_k(
    retrieved_indices: list[int],
    relevant_indices: set[int],
    k: int,
) -> float:
    """
    Calculate Recall@K.

    Recall@K =
        relevant retrieved within K
        /
        total relevant corpus units
    """

    if not relevant_indices:
        return 0.0

    retrieved_top_k = set(
        retrieved_indices[:k]
    )

    relevant_retrieved = (
        retrieved_top_k
        & relevant_indices
    )

    return (
        len(relevant_retrieved)
        / len(relevant_indices)
    )


def reciprocal_rank(
    retrieved_indices: list[int],
    relevant_indices: set[int],
) -> float:
    """
    Calculate reciprocal rank of the first relevant result.
    """

    if not relevant_indices:
        return 0.0

    for rank, corpus_index in enumerate(
        retrieved_indices,
        start=1,
    ):

        if corpus_index in relevant_indices:
            return 1.0 / rank

    return 0.0


# ======================================================================
# DENSE EVALUATOR
# ======================================================================


class DenseBaselineEvaluator:
    """
    Phase 5 Task 4.

    Standalone dense retrieval evaluation using:

        Model:
            BAAI/bge-base-en-v1.5

        Embeddings:
            L2-normalized

        FAISS:
            IndexFlatIP

        Similarity:
            cosine similarity through inner product

        Benchmark:
            frozen CUAD test split

        Metrics:
            Recall@5
            Recall@10
            MRR
    """

    def __init__(self) -> None:

        print()
        print(
            "PHASE 5 TASK 4 - DENSE RETRIEVAL EVALUATION"
        )
        print(
            "============================================"
        )
        print()

        # --------------------------------------------------------------
        # Load benchmark
        # --------------------------------------------------------------

        self.benchmark = load_json(
            BENCHMARK_SPLITS
        )

        self.cuad = load_json(
            CUAD_PARSED
        )

        self.test_split = get_test_split(
            self.benchmark
        )

        self.test_document_ids = (
            get_test_document_ids(
                self.test_split
            )
        )

        self.questions = (
            self.test_split.get(
                "questions",
                [],
            )
        )

        if not isinstance(
            self.questions,
            list,
        ):
            raise ValueError(
                "Test questions are not stored "
                "as a list."
            )

        self.gold_map = build_gold_map(
            self.test_split
        )

        # --------------------------------------------------------------
        # Benchmark information
        # --------------------------------------------------------------

        print(
            "BENCHMARK"
        )
        print(
            "---------"
        )
        print(
            f"Frozen test documents: "
            f"{len(self.test_document_ids)}"
        )
        print(
            f"Test questions:        "
            f"{len(self.questions)}"
        )
        print(
            f"Questions with gold:   "
            f"{len(self.gold_map)}"
        )
        print()

        # --------------------------------------------------------------
        # Build corpus
        # --------------------------------------------------------------

        self.corpus = build_test_corpus(
            cuad_data=self.cuad,
            test_document_ids=(
                self.test_document_ids
            ),
        )

        corpus_documents = {
            str(item["document_id"])
            for item in self.corpus
        }

        missing_documents = (
            self.test_document_ids
            - corpus_documents
        )

        if missing_documents:
            raise AssertionError(
                "Dense benchmark corpus is missing "
                f"{len(missing_documents)} frozen "
                "test documents."
            )

        print(
            "DENSE BENCHMARK CORPUS"
        )
        print(
            "----------------------"
        )
        print(
            f"Corpus paragraphs: "
            f"{len(self.corpus)}"
        )
        print(
            f"Corpus documents:  "
            f"{len(corpus_documents)}"
        )
        print(
            "Corpus alignment: PASS"
        )
        print()

        # --------------------------------------------------------------
        # Load model
        # --------------------------------------------------------------

        print(
            "DENSE MODEL"
        )
        print(
            "-----------"
        )
        print(
            f"Model: {MODEL_NAME}"
        )
        print(
            "Loading model..."
        )

        self.model = SentenceTransformer(
            MODEL_NAME
        )

        print(
            "Model loading: PASS"
        )
        print()

        self.embeddings: (
            np.ndarray | None
        ) = None

        self.index: (
            faiss.IndexFlatIP | None
        ) = None

    # ==================================================================
    # SAVE CORPUS
    # ==================================================================

    def save_corpus(self) -> None:
        """Persist the frozen dense evaluation corpus."""

        payload = {
            "schema_version": (
                "phase5-task4-dense-corpus-v1"
            ),
            "phase": 5,
            "task": 4,
            "retrieval_method": (
                "dense_semantic"
            ),
            "embedding_model": MODEL_NAME,
            "index_type": (
                "FAISS IndexFlatIP"
            ),
            "similarity_metric": (
                "cosine_similarity_via_inner_product"
            ),
            "split": "test",
            "document_count": len(
                self.test_document_ids
            ),
            "corpus_chunk_count": len(
                self.corpus
            ),
            "corpus": self.corpus,
        }

        save_json(
            OUTPUT_CORPUS,
            payload,
        )

        print(
            f"Benchmark corpus saved: "
            f"{OUTPUT_CORPUS}"
        )

    # ==================================================================
    # BUILD DENSE INDEX
    # ==================================================================

    def build_index(self) -> None:
        """
        Encode the frozen benchmark corpus and build
        a FAISS IndexFlatIP.
        """

        texts = [
            item["text"]
            for item in self.corpus
        ]

        print()
        print(
            "COMPUTING DENSE CORPUS EMBEDDINGS"
        )
        print(
            "---------------------------------"
        )
        print(
            f"Corpus paragraphs: {len(texts)}"
        )
        print(
            f"Model:             {MODEL_NAME}"
        )

        start_time = time.perf_counter()

        embeddings = self.model.encode(
            texts,
            batch_size=16,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        embedding_seconds = (
            time.perf_counter()
            - start_time
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        # --------------------------------------------------------------
        # Validation
        # --------------------------------------------------------------

        if embeddings.ndim != 2:
            raise AssertionError(
                "Dense embeddings must be 2-D. "
                f"Received: {embeddings.shape}"
            )

        if embeddings.shape[0] != len(
            self.corpus
        ):
            raise AssertionError(
                "Embedding count does not match "
                "corpus paragraph count."
            )

        if not np.isfinite(
            embeddings
        ).all():
            raise AssertionError(
                "Dense embeddings contain "
                "non-finite values."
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
                "Dense embeddings are not "
                "L2-normalized."
            )

        # --------------------------------------------------------------
        # FAISS
        # --------------------------------------------------------------

        dimension = int(
            embeddings.shape[1]
        )

        index = faiss.IndexFlatIP(
            dimension
        )

        index.add(
            embeddings
        )

        if index.ntotal != len(
            self.corpus
        ):
            raise AssertionError(
                "FAISS vector count does not "
                "match corpus count."
            )

        self.embeddings = embeddings
        self.index = index

        print()
        print(
            "DENSE INDEX"
        )
        print(
            "-----------"
        )
        print(
            f"Embedding dimension: "
            f"{dimension}"
        )
        print(
            f"FAISS vectors:       "
            f"{index.ntotal}"
        )
        print(
            f"Embedding time:      "
            f"{embedding_seconds:.4f}s"
        )
        print(
            "Normalization:       PASS"
        )
        print(
            "FAISS IndexFlatIP:   PASS"
        )

    # ==================================================================
    # EVALUATE QUESTIONS
    # ==================================================================

    def evaluate(self) -> dict[str, Any]:

        if self.index is None:
            raise RuntimeError(
                "Dense index has not been built."
            )

        print()
        print(
            "EVALUATING FROZEN TEST SPLIT"
        )
        print(
            "----------------------------"
        )

        reciprocal_ranks: list[
            float
        ] = []

        recall5_values: list[
            float
        ] = []

        recall10_values: list[
            float
        ] = []

        per_query: list[
            dict[str, Any]
        ] = []

        skipped = 0
        evaluated = 0

        retrieval_start = (
            time.perf_counter()
        )

        for question_number, question in enumerate(
            self.questions,
            start=1,
        ):

            if not isinstance(
                question,
                dict,
            ):
                skipped += 1
                continue

            question_id = question.get(
                "question_id"
            )

            if not question_id:
                skipped += 1
                continue

            question_id = str(
                question_id
            )

            gold_answers = (
                self.gold_map.get(
                    question_id,
                    [],
                )
            )

            if not gold_answers:
                skipped += 1
                continue

            query = question.get(
                "question_text"
            )

            if not isinstance(
                query,
                str,
            ) or not query.strip():

                query = question.get(
                    "question",
                    "",
                )

            if not isinstance(
                query,
                str,
            ) or not query.strip():

                skipped += 1
                continue

            # ----------------------------------------------------------
            # Encode query
            # ----------------------------------------------------------

            query_embedding = (
                self.model.encode(
                    [query],
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            )

            query_embedding = np.asarray(
                query_embedding,
                dtype=np.float32,
            )

            if query_embedding.shape != (
                1,
                self.index.d,
            ):
                raise AssertionError(
                    "Query embedding dimension "
                    "does not match FAISS index."
                )

            # ----------------------------------------------------------
            # Search
            # ----------------------------------------------------------

            scores, indices = (
                self.index.search(
                    query_embedding,
                    min(
                        MAX_RETRIEVAL_K,
                        len(self.corpus),
                    ),
                )
            )

            retrieved_indices: list[
                int
            ] = []

            retrieved_results: list[
                dict[str, Any]
            ] = []

            for rank, (
                score,
                corpus_index,
            ) in enumerate(
                zip(
                    scores[0],
                    indices[0],
                ),
                start=1,
            ):

                if corpus_index < 0:
                    continue

                corpus_index = int(
                    corpus_index
                )

                retrieved_indices.append(
                    corpus_index
                )

                corpus_item = self.corpus[
                    corpus_index
                ]

                retrieved_results.append(
                    {
                        "rank": rank,
                        "score": float(
                            score
                        ),
                        "corpus_index": (
                            corpus_index
                        ),
                        "document_id": (
                            corpus_item[
                                "document_id"
                            ]
                        ),
                        "document_title": (
                            corpus_item[
                                "document_title"
                            ]
                        ),
                        "paragraph_index": (
                            corpus_item[
                                "paragraph_index"
                            ]
                        ),
                    }
                )

            # ----------------------------------------------------------
            # Relevance
            # ----------------------------------------------------------

            relevant_indices = (
                get_relevant_corpus_indices(
                    self.corpus,
                    gold_answers,
                )
            )

            if not relevant_indices:
                skipped += 1
                continue

            # ----------------------------------------------------------
            # Metrics
            # ----------------------------------------------------------

            r5 = recall_at_k(
                retrieved_indices,
                relevant_indices,
                5,
            )

            r10 = recall_at_k(
                retrieved_indices,
                relevant_indices,
                10,
            )

            rr = reciprocal_rank(
                retrieved_indices,
                relevant_indices,
            )

            recall5_values.append(
                r5
            )

            recall10_values.append(
                r10
            )

            reciprocal_ranks.append(
                rr
            )

            # ----------------------------------------------------------
            # Per-query record
            # ----------------------------------------------------------

            per_query.append(
                {
                    "question_number": (
                        question_number
                    ),
                    "question_id": question_id,
                    "document_id": question.get(
                        "document_id"
                    ),
                    "question_text": query,
                    "gold_answers": (
                        gold_answers
                    ),
                    "gold_relevant_corpus_indices": (
                        sorted(
                            relevant_indices
                        )
                    ),
                    "retrieved_results": (
                        retrieved_results
                    ),
                    "metrics": {
                        "Recall@5": r5,
                        "Recall@10": r10,
                        "MRR": rr,
                    },
                }
            )

            evaluated += 1

            if (
                evaluated % 100
                == 0
            ):
                print(
                    f"Processed: "
                    f"{evaluated}/"
                    f"{len(self.questions)}"
                )

        retrieval_seconds = (
            time.perf_counter()
            - retrieval_start
        )

        if evaluated == 0:
            raise RuntimeError(
                "No benchmark questions were "
                "successfully evaluated."
            )

        # ==================================================================
        # Aggregate metrics
        # ==================================================================

        recall5 = float(
            np.mean(
                recall5_values
            )
        )

        recall10 = float(
            np.mean(
                recall10_values
            )
        )

        mrr = float(
            np.mean(
                reciprocal_ranks
            )
        )

        evaluation = {
            "schema_version": (
                "phase5-task4-dense-evaluation-v1"
            ),
            "phase": 5,
            "task": 4,
            "task_name": (
                "Standalone Dense Retrieval Evaluation"
            ),
            "retrieval_method": (
                "dense_semantic"
            ),
            "embedding_model": MODEL_NAME,
            "index_type": (
                "FAISS IndexFlatIP"
            ),
            "similarity_metric": (
                "cosine_similarity_via_inner_product"
            ),
            "normalized_embeddings": True,
            "benchmark": {
                "source": (
                    "outputs/benchmark_splits.json"
                ),
                "split": "test",
                "frozen_test_documents": len(
                    self.test_document_ids
                ),
                "test_questions": len(
                    self.questions
                ),
                "questions_with_gold_answers": len(
                    self.gold_map
                ),
                "questions_evaluated": (
                    evaluated
                ),
                "questions_skipped": (
                    skipped
                ),
                "corpus_paragraphs": len(
                    self.corpus
                ),
            },
            "metrics": {
                "Recall@5": recall5,
                "Recall@10": recall10,
                "MRR": mrr,
            },
            "timing": {
                "retrieval_seconds": (
                    retrieval_seconds
                ),
                "evaluated_queries_per_second": (
                    evaluated
                    / retrieval_seconds
                    if retrieval_seconds > 0
                    else 0.0
                ),
            },
            "status": "PASS",
        }

        # ==================================================================
        # Save outputs
        # ==================================================================

        save_json(
            OUTPUT_RESULTS,
            evaluation,
        )

        save_json(
            OUTPUT_PER_QUERY,
            {
                "schema_version": (
                    "phase5-task4-dense-per-query-v1"
                ),
                "phase": 5,
                "task": 4,
                "retrieval_method": (
                    "dense_semantic"
                ),
                "embedding_model": MODEL_NAME,
                "queries": per_query,
            },
        )

        # ==================================================================
        # Console results
        # ==================================================================

        print()
        print(
            "DENSE BASELINE RESULTS"
        )
        print(
            "----------------------"
        )
        print(
            f"Queries evaluated: "
            f"{evaluated}"
        )
        print(
            f"Queries skipped:   "
            f"{skipped}"
        )
        print()
        print(
            f"Recall@5:  "
            f"{recall5:.6f}"
        )
        print(
            f"Recall@10: "
            f"{recall10:.6f}"
        )
        print(
            f"MRR:       "
            f"{mrr:.6f}"
        )
        print()
        print(
            "STATUS: PASS"
        )
        print()
        print(
            f"Evaluation: "
            f"{OUTPUT_RESULTS}"
        )
        print(
            f"Per-query:  "
            f"{OUTPUT_PER_QUERY}"
        )
        print(
            f"Corpus:     "
            f"{OUTPUT_CORPUS}"
        )

        return evaluation


# ======================================================================
# MAIN
# ======================================================================


def main() -> int:

    try:

        evaluator = (
            DenseBaselineEvaluator()
        )

        evaluator.save_corpus()

        evaluator.build_index()

        evaluator.evaluate()

        return 0

    except Exception as exc:

        print(
            f"ERROR: "
            f"{type(exc).__name__}: "
            f"{exc}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":
    raise SystemExit(
        main()
    )