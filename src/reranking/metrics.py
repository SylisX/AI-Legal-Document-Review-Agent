from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
SCOPE_DIR = OUTPUT_DIR / "phase11_task4_scope_experiment"

PER_QUERY_PATH = SCOPE_DIR / "per_query_results.json"
SCOPED_RERANK_PATH = SCOPE_DIR / "scoped_reranked_full.json"
GLOBAL_RERANK_PATH = OUTPUT_DIR / "phase7_task2_reranked_per_query.json"
CORPUS_PATH = OUTPUT_DIR / "bm25_benchmark_corpus.json"
SCHEMA_PATH = OUTPUT_DIR / "benchmark_schema.json"
PARSED_PATH = OUTPUT_DIR / "cuad_parsed.json"
OUTPUT_CSV_PATH = OUTPUT_DIR / "phase14_task1_retrieval_metrics.csv"

EXPECTED_QUESTIONS = 924
K_VALUES = (1, 5, 10)

METHODS = (
    ("BM25", "bm25"),
    ("Dense", "dense"),
    ("Hybrid RRF", "hybrid"),
    ("Cross-Encoder", "cross_encoder"),
)


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Required input file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def normalize_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""

    return " ".join(value.split()).casefold()


def rows_by_question_id(
    rows: list[dict[str, Any]],
    source_name: str,
) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}

    for row in rows:
        question_id = row.get("question_id")

        if not question_id:
            raise ValueError(
                f"{source_name} contains a row without question_id."
            )

        question_id = str(question_id)
        if question_id in indexed:
            raise ValueError(
                f"{source_name} contains duplicate question_id: "
                f"{question_id}"
            )

        indexed[question_id] = row

    return indexed


def ordered_candidates(
    candidates: list[dict[str, Any]],
    rank_field: str,
) -> list[dict[str, Any]]:
    indexed = list(enumerate(candidates))

    def sort_key(
        item: tuple[int, dict[str, Any]],
    ) -> tuple[int, int]:
        original_position, candidate = item
        rank = candidate.get(rank_field)

        if isinstance(rank, int):
            return rank, original_position

        return original_position + 1, original_position

    ordered = [
        candidate
        for _, candidate in sorted(indexed, key=sort_key)
    ]

    seen_chunk_ids: set[str] = set()
    for candidate in ordered:
        chunk_id = candidate.get("chunk_id")

        if not chunk_id:
            raise ValueError("A retrieved candidate is missing chunk_id.")

        chunk_id = str(chunk_id)
        if chunk_id in seen_chunk_ids:
            raise ValueError(
                f"Duplicate retrieved chunk ID: {chunk_id}"
            )
        seen_chunk_ids.add(chunk_id)

    return ordered


def build_source_paragraph_index(
    parsed_data: dict[str, Any],
) -> dict[tuple[str, int], str]:
    paragraphs: dict[tuple[str, int], str] = {}

    for contract in parsed_data.get("contracts", []):
        document_id = contract.get("contract_id")
        if not document_id:
            raise ValueError("A parsed contract is missing contract_id.")

        for paragraph in contract.get("paragraphs", []):
            paragraph_index = paragraph.get("paragraph_index")
            source_text = paragraph.get("context")

            if not isinstance(paragraph_index, int):
                raise ValueError(
                    f"Invalid paragraph index in document {document_id}."
                )

            if not isinstance(source_text, str):
                raise ValueError(
                    f"Missing source text for document {document_id}, "
                    f"paragraph {paragraph_index}."
                )

            paragraphs[(str(document_id), paragraph_index)] = source_text

    return paragraphs


@lru_cache(maxsize=2048)
def source_word_spans(source_text: str) -> tuple[tuple[int, int], ...]:
    """Return word spans using the corpus builder's whitespace rule."""
    return tuple(
        match.span()
        for match in re.finditer(r"\S+", source_text)
    )


def validate_gold_answer(
    answer: dict[str, Any],
    source_paragraphs: dict[tuple[str, int], str],
) -> None:
    document_id = str(answer.get("document_id"))
    paragraph_index = answer.get("paragraph_index")
    source_text = source_paragraphs.get(
        (document_id, paragraph_index)
    )

    if source_text is None:
        raise ValueError(
            f"Source paragraph not found for answer "
            f"{answer.get('answer_id')}."
        )

    char_start = answer.get("char_start")
    char_end = answer.get("char_end")

    if (
        not isinstance(char_start, int)
        or not isinstance(char_end, int)
        or not 0 <= char_start < char_end <= len(source_text)
    ):
        raise ValueError(
            f"Invalid character offsets for answer "
            f"{answer.get('answer_id')}."
        )

    source_slice = source_text[char_start:char_end]
    answer_text = answer.get("text", "")

    if normalize_text(source_slice) != normalize_text(answer_text):
        raise ValueError(
            f"Gold answer text does not match its source span: "
            f"{answer.get('answer_id')}."
        )


def chunk_overlaps_answer_span(
    answer: dict[str, Any],
    chunk: dict[str, Any],
    target_document_id: str,
    source_paragraphs: dict[tuple[str, int], str],
) -> bool:
    """Determine relevance by overlap with an original-source answer span."""

    if str(answer.get("document_id")) != target_document_id:
        return False

    if str(chunk.get("document_id")) != target_document_id:
        return False

    paragraph_index = answer.get("paragraph_index")
    if paragraph_index != chunk.get("paragraph_index"):
        return False

    source_text = source_paragraphs.get(
        (target_document_id, paragraph_index)
    )
    if source_text is None:
        raise ValueError(
            f"Source paragraph not found for document "
            f"{target_document_id}, paragraph {paragraph_index}."
        )

    answer_start = answer.get("char_start")
    answer_end = answer.get("char_end")

    if (
        not isinstance(answer_start, int)
        or not isinstance(answer_end, int)
        or not 0 <= answer_start < answer_end <= len(source_text)
    ):
        raise ValueError(
            f"Invalid gold character span for answer "
            f"{answer.get('answer_id')}."
        )

    word_start = chunk.get("word_start")
    word_end = chunk.get("word_end")
    word_spans = source_word_spans(source_text)

    if (
        not isinstance(word_start, int)
        or not isinstance(word_end, int)
        or not 0 <= word_start < word_end <= len(word_spans)
    ):
        raise ValueError(
            f"Invalid word offsets for chunk {chunk.get('chunk_id')}."
        )

    chunk_start = word_spans[word_start][0]
    chunk_end = word_spans[word_end - 1][1]

    # Both intervals are half-open: [start, end).
    return max(answer_start, chunk_start) < min(answer_end, chunk_end)


def evaluate_query(
    candidates: list[dict[str, Any]],
    answers: list[dict[str, Any]],
    target_document_id: str,
    chunk_index: dict[str, dict[str, Any]],
    chunks_by_document: dict[str, list[dict[str, Any]]],
    source_paragraphs: dict[tuple[str, int], str],
) -> dict[str, float]:
    if not answers:
        raise ValueError("A benchmark question has no valid gold answers.")

    answer_by_id = {
        str(answer["answer_id"]): answer
        for answer in answers
    }

    if len(answer_by_id) != len(answers):
        raise ValueError("Duplicate gold answer IDs found for one question.")

    # The complete relevant chunk set for this query's target contract.
    target_chunks = chunks_by_document.get(target_document_id, [])
    relevant_chunk_ids: set[str] = set()

    for chunk in target_chunks:
        if any(
            chunk_overlaps_answer_span(
                answer,
                chunk,
                target_document_id,
                source_paragraphs,
            )
            for answer in answers
        ):
            relevant_chunk_ids.add(str(chunk["chunk_id"]))

    if not relevant_chunk_ids:
        raise ValueError(
            "No corpus chunks overlap the valid gold answer spans for "
            f"document {target_document_id}."
        )

    retrieved_chunk_ids: list[str] = []
    retrieved_relevant_flags: list[bool] = []
    answer_ids_by_rank: list[set[str]] = []

    for candidate in candidates:
        chunk_id = str(candidate["chunk_id"])
        chunk = chunk_index.get(chunk_id)

        if chunk is None:
            raise ValueError(
                f"Retrieved chunk not found in corpus: {chunk_id}"
            )

        retrieved_chunk_ids.append(chunk_id)
        retrieved_relevant_flags.append(
            chunk_id in relevant_chunk_ids
        )

        matched_answer_ids = {
            answer_id
            for answer_id, answer in answer_by_id.items()
            if chunk_overlaps_answer_span(
                answer,
                chunk,
                target_document_id,
                source_paragraphs,
            )
        }
        answer_ids_by_rank.append(matched_answer_ids)

    metrics: dict[str, float] = {}

    for k in K_VALUES:
        top_relevant_flags = retrieved_relevant_flags[:k]
        precision = sum(top_relevant_flags) / k

        # Chunk-level Recall uses the same relevant-chunk unit as Precision.
        top_retrieved_chunk_ids = set(retrieved_chunk_ids[:k])
        retrieved_relevant_chunk_ids = (
            top_retrieved_chunk_ids.intersection(relevant_chunk_ids)
        )
        chunk_recall = (
            len(retrieved_relevant_chunk_ids)
            / len(relevant_chunk_ids)
        )

        f1 = (
            2 * precision * chunk_recall / (precision + chunk_recall)
            if precision + chunk_recall
            else 0.0
        )

        # Span recall is retained separately for comparison with Phase 11.
        retrieved_answer_ids: set[str] = set()
        for answer_ids in answer_ids_by_rank[:k]:
            retrieved_answer_ids.update(answer_ids)

        span_recall = len(retrieved_answer_ids) / len(answer_by_id)

        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank, is_relevant in enumerate(
                top_relevant_flags,
                start=1,
            )
            if is_relevant
        )

        ideal_relevant_count = min(len(relevant_chunk_ids), k)
        idcg = sum(
            1.0 / math.log2(rank + 1)
            for rank in range(1, ideal_relevant_count + 1)
        )
        ndcg = dcg / idcg if idcg else 0.0

        metrics[f"Precision@{k}"] = precision
        metrics[f"Recall@{k}"] = chunk_recall
        metrics[f"F1@{k}"] = f1
        metrics[f"SpanRecall@{k}"] = span_recall
        metrics[f"nDCG@{k}"] = ndcg

    first_relevant_rank = next(
        (
            rank
            for rank, is_relevant in enumerate(
                retrieved_relevant_flags,
                start=1,
            )
            if is_relevant
        ),
        None,
    )
    metrics["MRR"] = (
        1.0 / first_relevant_rank
        if first_relevant_rank is not None
        else 0.0
    )

    return metrics


def mean_metrics(
    per_query_metrics: list[dict[str, float]],
) -> dict[str, float]:
    if not per_query_metrics:
        raise ValueError("No per-question metrics were computed.")

    metric_names = per_query_metrics[0].keys()

    return {
        metric_name: sum(
            row[metric_name]
            for row in per_query_metrics
        ) / len(per_query_metrics)
        for metric_name in metric_names
    }


def print_table(
    scope: str,
    results: dict[str, dict[str, float]],
    question_count: int,
) -> None:
    print()
    print(f"{scope.upper()} RETRIEVAL METRICS")
    print("-" * 164)
    print(f"Questions evaluated: {question_count}")

    print(f"{'Method':<17}", end="")
    for k in K_VALUES:
        print(
            f"{'P@' + str(k):>9}"
            f"{'R@' + str(k):>9}"
            f"{'F1@' + str(k):>9}"
            f"{'SpanR@' + str(k):>10}"
            f"{'nDCG@' + str(k):>10}",
            end="",
        )
    print(f"{'MRR':>9}")
    print("-" * 164)

    for method_name, _ in METHODS:
        metrics = results[method_name]
        print(f"{method_name:<17}", end="")

        for k in K_VALUES:
            print(
                f"{metrics[f'Precision@{k}']:>9.6f}"
                f"{metrics[f'Recall@{k}']:>9.6f}"
                f"{metrics[f'F1@{k}']:>9.6f}"
                f"{metrics[f'SpanRecall@{k}']:>10.6f}"
                f"{metrics[f'nDCG@{k}']:>10.6f}",
                end="",
            )

        print(f"{metrics['MRR']:>9.6f}")

def main() -> None:
    print("PHASE 14 TASK 1 — GLOBAL AND SCOPED RETRIEVAL METRICS")
    print("------------------------------------------------------")
    print("Loading saved benchmark and retrieval results...")

    per_query_rows = load_json(PER_QUERY_PATH)
    scoped_rerank_data = load_json(SCOPED_RERANK_PATH)
    global_rerank_rows = load_json(GLOBAL_RERANK_PATH)
    corpus_data = load_json(CORPUS_PATH)
    schema_data = load_json(SCHEMA_PATH)
    parsed_data = load_json(PARSED_PATH)

    if not isinstance(per_query_rows, list):
        raise ValueError(
            "The saved scope experiment must contain a list."
        )

    scoped_rerank_rows = scoped_rerank_data.get("results")
    if not isinstance(scoped_rerank_rows, list):
        raise ValueError(
            "Scoped reranking output must contain a results list."
        )

    if not isinstance(global_rerank_rows, list):
        raise ValueError(
            "Global reranking output must contain a list."
        )

    chunks = corpus_data.get("chunks")
    if not isinstance(chunks, list):
        raise ValueError(
            "The benchmark corpus does not contain a chunks list."
        )

    question_ids = [
        row.get("question_id")
        for row in per_query_rows
    ]

    if (
        len(question_ids) != EXPECTED_QUESTIONS
        or any(not question_id for question_id in question_ids)
    ):
        raise ValueError(
            f"Expected {EXPECTED_QUESTIONS} benchmark questions; "
            f"found {len(question_ids)}."
        )

    if len(question_ids) != len(set(question_ids)):
        raise ValueError(
            "The benchmark retrieval results contain duplicate IDs."
        )

    expected_ids = {str(question_id) for question_id in question_ids}

    scoped_rerank_by_id = rows_by_question_id(
        scoped_rerank_rows,
        "Scoped cross-encoder output",
    )
    global_rerank_by_id = rows_by_question_id(
        global_rerank_rows,
        "Global cross-encoder output",
    )

    if set(scoped_rerank_by_id) != expected_ids:
        raise ValueError(
            "Scoped cross-encoder results do not match the "
            "924-question set."
        )

    if set(global_rerank_by_id) != expected_ids:
        raise ValueError(
            "Global cross-encoder results do not match the "
            "924-question set."
        )

    source_paragraphs = build_source_paragraph_index(parsed_data)

    answers_by_question: dict[
        str,
        list[dict[str, Any]],
    ] = defaultdict(list)

    for answer in schema_data.get("ground_truth_answers", []):
        if answer.get("answer_status") != "valid":
            continue

        question_id = str(answer.get("question_id"))
        if question_id not in expected_ids:
            continue

        validate_gold_answer(answer, source_paragraphs)
        answers_by_question[question_id].append(answer)

    chunk_index: dict[str, dict[str, Any]] = {}
    chunks_by_document: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for chunk in chunks:
        chunk_id = chunk.get("chunk_id")
        document_id = chunk.get("document_id")

        if not chunk_id or not document_id:
            raise ValueError(
                "A corpus chunk is missing its ID or document ID."
            )

        chunk_id = str(chunk_id)
        document_id = str(document_id)

        if chunk_id in chunk_index:
            raise ValueError(f"Duplicate corpus chunk ID: {chunk_id}")

        chunk_index[chunk_id] = chunk
        chunks_by_document[document_id].append(chunk)

    scoped_per_query: dict[
        str,
        list[dict[str, float]],
    ] = {
        method_name: []
        for method_name, _ in METHODS
    }
    global_per_query: dict[
        str,
        list[dict[str, float]],
    ] = {
        method_name: []
        for method_name, _ in METHODS
    }

    for number, row in enumerate(per_query_rows, start=1):
        question_id = str(row["question_id"])
        document_id = str(row["document_id"])
        answers = answers_by_question.get(question_id, [])

        if not answers:
            raise ValueError(
                f"No valid gold answer found for question {question_id}."
            )

        method_data = row.get("methods", {})

        for method_name, method_key in METHODS:
            if method_key == "cross_encoder":
                global_candidates = ordered_candidates(
                    global_rerank_by_id[question_id]["reranked_top_30"],
                    "cross_encoder_rank",
                )
                scoped_candidates = ordered_candidates(
                    scoped_rerank_by_id[question_id]["top_30"],
                    "cross_encoder_rank",
                )
            else:
                global_candidates = ordered_candidates(
                    method_data[f"global_{method_key}"]["top_50"],
                    "rank",
                )
                scoped_candidates = ordered_candidates(
                    method_data[f"scoped_{method_key}"]["top_50"],
                    "rank",
                )

            global_per_query[method_name].append(
                evaluate_query(
                    candidates=global_candidates,
                    answers=answers,
                    target_document_id=document_id,
                    chunk_index=chunk_index,
                    chunks_by_document=chunks_by_document,
                    source_paragraphs=source_paragraphs,
                )
            )
            scoped_per_query[method_name].append(
                evaluate_query(
                    candidates=scoped_candidates,
                    answers=answers,
                    target_document_id=document_id,
                    chunk_index=chunk_index,
                    chunks_by_document=chunks_by_document,
                    source_paragraphs=source_paragraphs,
                )
            )

        if number % 200 == 0 or number == len(per_query_rows):
            print(f"Processed {number}/{len(per_query_rows)} questions.")

    global_summary = {
        method: mean_metrics(values)
        for method, values in global_per_query.items()
    }
    scoped_summary = {
        method: mean_metrics(values)
        for method, values in scoped_per_query.items()
    }

    print_table("Global", global_summary, len(per_query_rows))
    print_table("Scoped", scoped_summary, len(per_query_rows))

    OUTPUT_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

    metric_fields = [
    f"{metric}@{k}"
    for k in K_VALUES
    for metric in (
        "Precision",
        "Recall",
        "F1",
        "SpanRecall",
        "nDCG",
    )
] + ["MRR"]

    with OUTPUT_CSV_PATH.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "scope",
                "method",
                "questions_evaluated",
                *metric_fields,
            ],
        )
        writer.writeheader()

        for scope, summary in (
            ("global", global_summary),
            ("scoped", scoped_summary),
        ):
            for method_name, _ in METHODS:
                writer.writerow(
                    {
                        "scope": scope,
                        "method": method_name,
                        "questions_evaluated": len(per_query_rows),
                        **{
                            field: (
                                f"{summary[method_name][field]:.6f}"
                            )
                            for field in metric_fields
                        },
                    }
                )

    print()
    print(f"Results saved to: {OUTPUT_CSV_PATH}")
    print(
        "Metrics are macro-averaged across the same "
        f"{len(per_query_rows)} questions."
    )
    print("F1@k uses chunk-level Precision@k and Recall@k.")
    print("SpanRecall@k is reported separately for Phase 11 comparison.")
    print("Relevance uses overlap with valid gold character spans.")
    print("No API calls were made.")
    print("PHASE 14 TASK 1 RETRIEVAL METRICS: PASS")


if __name__ == "__main__":
    main()