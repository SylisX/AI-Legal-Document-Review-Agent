from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_BENCHMARK_SPLITS = (
    PROJECT_ROOT / "outputs" / "benchmark_splits.json"
)

DEFAULT_CUAD_PARSED = (
    PROJECT_ROOT / "outputs" / "cuad_parsed.json"
)

DEFAULT_CORPUS_OUTPUT = (
    PROJECT_ROOT / "outputs" / "bm25_benchmark_corpus.json"
)

DEFAULT_EVALUATION_OUTPUT = (
    PROJECT_ROOT / "outputs" / "bm25_baseline_evaluation.json"
)

DEFAULT_PER_QUERY_OUTPUT = (
    PROJECT_ROOT / "outputs" / "bm25_baseline_per_query.json"
)


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------

def load_json(path: Path) -> dict[str, Any]:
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
# Text processing
# ---------------------------------------------------------------------------

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """
    BM25 tokenizer.

    Keeps ordinary legal words and simple apostrophe/hyphen forms.
    """
    return [
        token.lower()
        for token in TOKEN_PATTERN.findall(text)
    ]


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


# ---------------------------------------------------------------------------
# Benchmark corpus construction
# ---------------------------------------------------------------------------

def build_benchmark_corpus(
    cuad_data: dict[str, Any],
    chunk_words: int = 220,
    overlap_words: int = 40,
) -> list[dict[str, Any]]:
    """
    Build BM25 retrieval chunks from CUAD contract paragraphs.

    The CUAD parser stores each contract's source text inside paragraphs.
    We create retrieval chunks without looking at the questions or answers.

    This prevents benchmark answer leakage.

    Each chunk stores:
      - chunk_id
      - document_id
      - contract_index
      - document_title
      - paragraph_index
      - text
      - word_start
      - word_end
    """

    if chunk_words <= 0:
        raise ValueError("chunk_words must be > 0")

    if overlap_words < 0:
        raise ValueError("overlap_words must be >= 0")

    if overlap_words >= chunk_words:
        raise ValueError(
            "overlap_words must be smaller than chunk_words"
        )

    step = chunk_words - overlap_words

    chunks: list[dict[str, Any]] = []

    for contract in cuad_data.get("contracts", []):
        document_id = contract["contract_id"]
        contract_index = contract.get("contract_index")
        title = contract.get("title", "")

        for paragraph in contract.get("paragraphs", []):
            paragraph_index = paragraph["paragraph_index"]
            context = paragraph.get("context", "")

            if not context.strip():
                continue

            words = context.split()

            if not words:
                continue

            if len(words) <= chunk_words:
                starts = [0]
            else:
                starts = range(
                    0,
                    len(words),
                    step,
                )

            for chunk_number, start in enumerate(starts, start=1):
                end = min(
                    start + chunk_words,
                    len(words),
                )

                chunk_text = " ".join(words[start:end])

                chunk_id = (
                    f"{document_id}"
                    f"__p{paragraph_index}"
                    f"__c{chunk_number:04d}"
                )

                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "document_id": document_id,
                        "contract_index": contract_index,
                        "document_title": title,
                        "paragraph_index": paragraph_index,
                        "text": chunk_text,
                        "word_start": start,
                        "word_end": end,
                    }
                )

                if end >= len(words):
                    break

    return chunks


# ---------------------------------------------------------------------------
# Gold-answer mapping
# ---------------------------------------------------------------------------

def build_gold_answer_map(
    test_split: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """
    Map question_id -> valid gold answers.

    Multiple gold answers are allowed.
    """

    gold: dict[str, list[dict[str, Any]]] = {}

    for answer in test_split.get("ground_truth_answers", []):
        if answer.get("answer_status") != "valid":
            continue

        question_id = answer["question_id"]

        gold.setdefault(question_id, []).append(answer)

    return gold


def answer_text_is_in_chunk(
    answer: dict[str, Any],
    chunk: dict[str, Any],
    source_contracts: dict[str, dict[str, Any]],
) -> bool:
    """
    Determine whether a retrieved chunk contains a CUAD gold answer.

    Primary method:
      reconstruct the answer text and check whether it occurs in the
      retrieved chunk text.

    We additionally verify that the chunk belongs to the same document
    and paragraph as the gold answer.

    This is deliberately conservative.
    """

    if answer["document_id"] != chunk["document_id"]:
        return False

    if answer.get("paragraph_index") != chunk.get("paragraph_index"):
        return False

    answer_text = normalize_text(answer.get("text", ""))

    if not answer_text:
        return False

    chunk_text = normalize_text(chunk.get("text", ""))

    if answer_text.lower() in chunk_text.lower():
        return True

    return False


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def build_bm25(chunks: list[dict[str, Any]]) -> BM25Okapi:
    tokenized_corpus = [
        tokenize(chunk["text"])
        for chunk in chunks
    ]

    return BM25Okapi(tokenized_corpus)


def retrieve(
    bm25: BM25Okapi,
    chunks: list[dict[str, Any]],
    query: str,
    top_k: int,
) -> list[dict[str, Any]]:

    if not query.strip():
        return []

    tokenized_query = tokenize(query)

    if not tokenized_query:
        return []

    scores = bm25.get_scores(tokenized_query)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True,
    )[:top_k]

    results: list[dict[str, Any]] = []

    for rank, index in enumerate(ranked_indices, start=1):
        chunk = chunks[index]

        results.append(
            {
                "rank": rank,
                "score": float(scores[index]),
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "document_title": chunk["document_title"],
                "paragraph_index": chunk["paragraph_index"],
                "text": chunk["text"],
            }
        )

    return results


# ---------------------------------------------------------------------------
# Relevance
# ---------------------------------------------------------------------------

def get_relevant_ranks(
    results: list[dict[str, Any]],
    answers: list[dict[str, Any]],
    chunks_by_id: dict[str, dict[str, Any]],
    source_contracts: dict[str, dict[str, Any]],
) -> list[int]:
    """
    Return ranks whose chunks contain at least one gold answer.
    """

    relevant_ranks: list[int] = []

    for result in results:
        chunk = chunks_by_id[result["chunk_id"]]

        relevant = any(
            answer_text_is_in_chunk(
                answer,
                chunk,
                source_contracts,
            )
            for answer in answers
        )

        if relevant:
            relevant_ranks.append(result["rank"])

    return relevant_ranks


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def recall_at_k(
    relevant_ranks: list[int],
    total_relevant: int,
    k: int,
) -> float:
    if total_relevant == 0:
        return 0.0

    retrieved_relevant = sum(
        1 for rank in relevant_ranks
        if rank <= k
    )

    return retrieved_relevant / total_relevant


def precision_at_k(
    relevant_ranks: list[int],
    k: int,
) -> float:
    if k <= 0:
        return 0.0

    retrieved_relevant = sum(
        1 for rank in relevant_ranks
        if rank <= k
    )

    return retrieved_relevant / k


def reciprocal_rank(
    relevant_ranks: list[int],
) -> float:
    if not relevant_ranks:
        return 0.0

    first_rank = min(relevant_ranks)

    return 1.0 / first_rank


def ndcg_at_k(
    relevant_ranks: list[int],
    k: int,
) -> float:
    """
    Binary relevance nDCG@k.

    A retrieved chunk is either:
      1 = contains a gold answer
      0 = does not.

    The ideal ranking puts all relevant chunks first.
    """

    if k <= 0:
        return 0.0

    gains = [
        1 if rank in relevant_ranks else 0
        for rank in range(1, k + 1)
    ]

    dcg = 0.0

    for position, gain in enumerate(gains, start=1):
        if gain:
            dcg += gain / math.log2(position + 1)

    ideal_relevant_count = min(
        len(relevant_ranks),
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
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(
    benchmark_splits: dict[str, Any],
    cuad_data: dict[str, Any],
    top_k: int = 10,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:

    test_split = benchmark_splits["splits"]["test"]

    test_questions = test_split.get("questions", [])

    test_document_ids = {
        document["document_id"]
        for document in test_split.get("documents", [])
    }

    print()
    print("BUILDING CUAD BM25 BENCHMARK CORPUS")
    print("-----------------------------------")

    start_time = time.perf_counter()

    chunks = build_benchmark_corpus(cuad_data)

    corpus_build_seconds = (
        time.perf_counter() - start_time
    )

    print(f"CUAD contracts available: {len(cuad_data.get('contracts', []))}")
    print(f"Test documents:            {len(test_document_ids)}")
    print(f"Benchmark chunks:          {len(chunks)}")
    print(
        f"Corpus construction time:   "
        f"{corpus_build_seconds:.4f}s"
    )

    # Restrict evaluation corpus to the frozen test documents.
    #
    # This is important:
    # validation/train documents must not participate in the test retrieval.
    test_chunks = [
        chunk
        for chunk in chunks
        if chunk["document_id"] in test_document_ids
    ]

    print(
        f"Test-split BM25 chunks:     "
        f"{len(test_chunks)}"
    )

    if not test_chunks:
        raise RuntimeError(
            "No BM25 chunks belong to the frozen test split."
        )

    save_json(
        DEFAULT_CORPUS_OUTPUT,
        {
            "schema_version": "phase4-task3-bm25-corpus-v1",
            "source": "outputs/cuad_parsed.json",
            "split_source": "outputs/benchmark_splits.json",
            "split": "test",
            "document_count": len(test_document_ids),
            "chunk_count": len(test_chunks),
            "chunk_words": 220,
            "overlap_words": 40,
            "answer_leakage": False,
            "chunks": test_chunks,
        },
    )

    print()
    print("BUILDING BM25 INDEX")
    print("--------------------")

    start_index = time.perf_counter()

    bm25 = build_bm25(test_chunks)

    index_build_seconds = (
        time.perf_counter() - start_index
    )

    print("BM25 index: READY")
    print(
        f"Index construction time: "
        f"{index_build_seconds:.4f}s"
    )

    chunks_by_id = {
        chunk["chunk_id"]: chunk
        for chunk in test_chunks
    }

    contracts_by_id = {
        contract["contract_id"]: contract
        for contract in cuad_data.get("contracts", [])
    }

    gold_answers = build_gold_answer_map(test_split)

    print()
    print("EVALUATING FROZEN TEST SPLIT")
    print("----------------------------")
    print(f"Questions: {len(test_questions)}")
    print(f"Questions with gold answers: {len(gold_answers)}")

    per_query: list[dict[str, Any]] = []

    metric_values = {
        "recall_at_5": [],
        "recall_at_10": [],
        "precision_at_5": [],
        "precision_at_10": [],
        "mrr": [],
        "ndcg_at_5": [],
        "ndcg_at_10": [],
    }

    evaluated_count = 0
    skipped_no_gold_answer = 0

    retrieval_start = time.perf_counter()

    for question_index, question in enumerate(
        test_questions,
        start=1,
    ):
        question_id = question["question_id"]
        query = question.get(
            "question_text",
            question.get("question_type", ""),
        )

        answers = gold_answers.get(question_id, [])

        # CUAD has impossible/unanswered questions.
        # They cannot be used to measure evidence retrieval.
        if not answers:
            skipped_no_gold_answer += 1
            continue

        results = retrieve(
            bm25=bm25,
            chunks=test_chunks,
            query=query,
            top_k=top_k,
        )

        relevant_ranks = get_relevant_ranks(
            results=results,
            answers=answers,
            chunks_by_id=chunks_by_id,
            source_contracts=contracts_by_id,
        )

        total_relevant = len(answers)

        r5 = recall_at_k(
            relevant_ranks,
            total_relevant,
            5,
        )

        r10 = recall_at_k(
            relevant_ranks,
            total_relevant,
            10,
        )

        p5 = precision_at_k(
            relevant_ranks,
            5,
        )

        p10 = precision_at_k(
            relevant_ranks,
            10,
        )

        mrr = reciprocal_rank(
            relevant_ranks,
        )

        n5 = ndcg_at_k(
            relevant_ranks,
            5,
        )

        n10 = ndcg_at_k(
            relevant_ranks,
            10,
        )

        metric_values["recall_at_5"].append(r5)
        metric_values["recall_at_10"].append(r10)
        metric_values["precision_at_5"].append(p5)
        metric_values["precision_at_10"].append(p10)
        metric_values["mrr"].append(mrr)
        metric_values["ndcg_at_5"].append(n5)
        metric_values["ndcg_at_10"].append(n10)

        per_query.append(
            {
                "question_index": question_index,
                "question_id": question_id,
                "document_id": question["document_id"],
                "question_type": question.get(
                    "question_type"
                ),
                "query": query,
                "gold_answer_count": len(answers),
                "gold_answers": [
                    {
                        "answer_id": answer.get("answer_id"),
                        "text": answer.get("text"),
                        "paragraph_index": answer.get(
                            "paragraph_index"
                        ),
                    }
                    for answer in answers
                ],
                "retrieved_results": results,
                "relevant_ranks": relevant_ranks,
                "metrics": {
                    "recall_at_5": r5,
                    "recall_at_10": r10,
                    "precision_at_5": p5,
                    "precision_at_10": p10,
                    "mrr": mrr,
                    "ndcg_at_5": n5,
                    "ndcg_at_10": n10,
                },
            }
        )

    retrieval_seconds = (
        time.perf_counter() - retrieval_start
    )

    def mean(values: list[float]) -> float:
        if not values:
            return 0.0
        return sum(values) / len(values)

    evaluation = {
        "schema_version": "phase4-task3-bm25-evaluation-v1",
        "phase": 4,
        "task": 3,
        "retriever": "BM25",
        "benchmark": {
            "source": "outputs/benchmark_splits.json",
            "split": "test",
            "document_count": len(test_document_ids),
            "question_count": len(test_questions),
            "evaluated_question_count": len(per_query),
            "skipped_no_gold_answer": skipped_no_gold_answer,
            "gold_answer_count": sum(
                len(values)
                for values in gold_answers.values()
            ),
        },
        "corpus": {
            "source": "outputs/cuad_parsed.json",
            "document_count": len(test_document_ids),
            "chunk_count": len(test_chunks),
            "chunk_words": 220,
            "overlap_words": 40,
            "answer_leakage": False,
        },
        "metrics": {
            "Recall@5": mean(
                metric_values["recall_at_5"]
            ),
            "Recall@10": mean(
                metric_values["recall_at_10"]
            ),
            "Precision@5": mean(
                metric_values["precision_at_5"]
            ),
            "Precision@10": mean(
                metric_values["precision_at_10"]
            ),
            "MRR": mean(
                metric_values["mrr"]
            ),
            "nDCG@5": mean(
                metric_values["ndcg_at_5"]
            ),
            "nDCG@10": mean(
                metric_values["ndcg_at_10"]
            ),
        },
        "timing": {
            "corpus_construction_seconds": corpus_build_seconds,
            "index_construction_seconds": index_build_seconds,
            "retrieval_seconds": retrieval_seconds,
            "evaluated_queries_per_second": (
                len(per_query) / retrieval_seconds
                if retrieval_seconds > 0
                else 0.0
            ),
        },
        "status": (
            "PASS"
            if len(per_query) > 0
            else "BLOCKED"
        ),
    }

    save_json(
        DEFAULT_PER_QUERY_OUTPUT,
        {
            "schema_version": (
                "phase4-task3-bm25-per-query-v1"
            ),
            "retriever": "BM25",
            "split": "test",
            "results": per_query,
        },
    )

    save_json(
        DEFAULT_EVALUATION_OUTPUT,
        evaluation,
    )

    return evaluation, per_query


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 4 Task 3 BM25 baseline evaluation "
            "on the frozen CUAD test split."
        )
    )

    parser.add_argument(
        "--benchmark",
        default=str(DEFAULT_BENCHMARK_SPLITS),
        help="Path to benchmark_splits.json",
    )

    parser.add_argument(
        "--cuad",
        default=str(DEFAULT_CUAD_PARSED),
        help="Path to cuad_parsed.json",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Maximum retrieval depth.",
    )

    args = parser.parse_args()

    benchmark_path = Path(args.benchmark)
    cuad_path = Path(args.cuad)

    if not benchmark_path.exists():
        raise FileNotFoundError(
            f"Benchmark file not found: {benchmark_path}"
        )

    if not cuad_path.exists():
        raise FileNotFoundError(
            f"CUAD parsed file not found: {cuad_path}"
        )

    benchmark_splits = load_json(
        benchmark_path
    )

    cuad_data = load_json(
        cuad_path
    )

    print()
    print("BM25 BASELINE EVALUATION")
    print("------------------------")
    print("Phase: 4")
    print("Task: 3")
    print()
    print(
        f"Benchmark: {benchmark_path}"
    )
    print(
        f"CUAD parsed: {cuad_path}"
    )

    evaluation, _ = evaluate(
        benchmark_splits=benchmark_splits,
        cuad_data=cuad_data,
        top_k=args.top_k,
    )

    print()
    print("BM25 BASELINE RESULTS")
    print("---------------------")

    metrics = evaluation["metrics"]

    for name, value in metrics.items():
        print(
            f"{name:<15} {value:.6f}"
        )

    print()
    print("STATUS:", evaluation["status"])

    print()
    print(
        "Output:",
        DEFAULT_EVALUATION_OUTPUT,
    )

    print(
        "Per-query:",
        DEFAULT_PER_QUERY_OUTPUT,
    )

    print(
        "Corpus:",
        DEFAULT_CORPUS_OUTPUT,
    )


if __name__ == "__main__":
    main()