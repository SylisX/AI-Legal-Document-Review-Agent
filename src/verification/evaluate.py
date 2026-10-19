"""Phase 14 Task 5: checkpointed evaluation of the frozen 924-question set."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.reranking.metrics import (
    build_source_paragraph_index,
    chunk_overlaps_answer_span,
    validate_gold_answer,
)
from src.verification.baseline import load_frozen_test_questions
from src.verification.groundedness_classifier import GroundednessClassifier
from src.verification.metrics import (
    PARTIALLY_SUPPORTED,
    SUPPORTED,
    UNVERIFIABLE,
    UNSUPPORTED,
    hallucination_rate,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

INPUTS = {
    "zero_shot": OUTPUTS_DIR / "phase14_task2_zero_shot_baseline.json",
    "dense_rag": OUTPUTS_DIR / "phase14_task3_dense_rag_baseline.json",
    "bm25_rag": OUTPUTS_DIR / "phase14_task4_bm25_baseline.json",
    "eglr_hv": OUTPUTS_DIR / "phase11_task4_gemini_scoped_full_results.json",
}
SCHEMA_PATH = OUTPUTS_DIR / "benchmark_schema.json"
PARSED_PATH = OUTPUTS_DIR / "cuad_parsed.json"
CORPUS_PATH = OUTPUTS_DIR / "bm25_benchmark_corpus.json"

CHECKPOINT_PATH = OUTPUTS_DIR / "phase14_task5_checkpoint.jsonl"
OUTPUT_JSON = OUTPUTS_DIR / "phase14_task5_automated_evaluation.json"
OUTPUT_CSV = OUTPUTS_DIR / "phase14_task5_automated_evaluation.csv"

EXPECTED_QUESTIONS = 924
CONDITION_NAMES = ("zero_shot", "dense_rag", "bm25_rag", "eglr_hv")
SCHEMA_VERSION = "phase14-task5-checkpoint-v1"
NLI_MODEL = "FacebookAI/roberta-large-mnli"
ENTAILMENT_THRESHOLD = 0.50
CONTRADICTION_THRESHOLD = 0.50


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file not found: {path}")
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def normalize_whitespace(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())


def load_frozen_evaluation_questions() -> dict[str, dict[str, str]]:
    """Select the common 924 IDs recorded in the complete Phase 11 run."""
    all_test_questions = load_frozen_test_questions()
    reference = load_json(INPUTS["eglr_hv"])
    question_ids = reference.get("benchmark_question_ids")

    if (
        not isinstance(question_ids, list)
        or len(question_ids) != EXPECTED_QUESTIONS
        or not all(isinstance(qid, str) for qid in question_ids)
        or len(set(question_ids)) != EXPECTED_QUESTIONS
    ):
        raise ValueError(
            "Phase 11 reference must contain exactly 924 unique question IDs."
        )

    missing = [qid for qid in question_ids if qid not in all_test_questions]
    if missing:
        raise ValueError(
            "Phase 11 contains an ID outside the held-out split: "
            f"{missing[0]}"
        )

    return {qid: all_test_questions[qid] for qid in question_ids}


def parse_answer(raw_content: Any) -> dict[str, Any] | None:
    if isinstance(raw_content, dict):
        return raw_content
    if not isinstance(raw_content, str):
        return None
    try:
        answer = json.loads(raw_content)
    except json.JSONDecodeError:
        return None
    return answer if isinstance(answer, dict) else None


def number_or_none(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def make_normalized_row(
    row: dict[str, Any],
    condition: dict[str, Any],
    answer_field: str,
) -> dict[str, Any]:
    return {
        "question_id": row.get("question_id"),
        "document_id": row.get("document_id"),
        "question_text": row.get("question_text"),
        "status": condition.get("status", row.get("status", "missing")),
        "raw_content": condition.get(answer_field),
        "validation": condition.get("structured_validation"),
        "latency_seconds": number_or_none(condition.get("latency_seconds")),
        "prompt_tokens": condition.get("prompt_tokens", 0),
        "completion_tokens": condition.get("completion_tokens", 0),
    }


def index_rows(
    rows: list[dict[str, Any]],
    condition_name: str,
    frozen_questions: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}

    for row in rows:
        qid = row.get("question_id")
        if not isinstance(qid, str) or qid not in frozen_questions:
            raise ValueError(f"{condition_name}: unknown question ID {qid!r}.")
        if qid in indexed:
            raise ValueError(f"{condition_name}: duplicate question ID {qid}.")

        frozen = frozen_questions[qid]
        if row.get("document_id") != frozen["document_id"]:
            raise ValueError(f"{condition_name}: document mismatch for {qid}.")
        if normalize_whitespace(row.get("question_text")) != normalize_whitespace(
            frozen["question_text"]
        ):
            raise ValueError(f"{condition_name}: question text mismatch for {qid}.")

        indexed[qid] = row

    if set(indexed) != set(frozen_questions):
        missing = set(frozen_questions) - set(indexed)
        extra = set(indexed) - set(frozen_questions)
        raise ValueError(
            f"{condition_name}: question set mismatch "
            f"(missing={len(missing)}, extra={len(extra)})."
        )

    unsuccessful = [
        qid for qid, row in indexed.items() if row.get("status") != "success"
    ]
    if unsuccessful:
        raise ValueError(
            f"{condition_name}: {len(unsuccessful)} unsuccessful answers; "
            f"first is {unsuccessful[0]}."
        )

    return indexed


def load_all_conditions(
    frozen_questions: dict[str, Any],
) -> dict[str, dict[str, dict[str, Any]]]:
    if len(frozen_questions) != EXPECTED_QUESTIONS:
        raise ValueError(
            f"Expected 924 selected questions; found {len(frozen_questions)}."
        )

    result: dict[str, dict[str, dict[str, Any]]] = {}

    zero = load_json(INPUTS["zero_shot"])
    if zero.get("status") != "complete":
        raise ValueError(f"Zero-shot run is not complete: {zero.get('status')}")
    zero_rows = zero.get("results")
    if not isinstance(zero_rows, list) or len(zero_rows) != EXPECTED_QUESTIONS:
        raise ValueError("Zero-shot output must contain 924 rows.")
    result["zero_shot"] = index_rows(
        [make_normalized_row(row, row, "answer") for row in zero_rows],
        "zero_shot",
        frozen_questions,
    )

    dense = load_json(INPUTS["dense_rag"])
    if dense.get("status") != "complete":
        raise ValueError(f"Dense RAG run is not complete: {dense.get('status')}")
    dense_rows = dense.get("results")
    if not isinstance(dense_rows, list) or len(dense_rows) != EXPECTED_QUESTIONS:
        raise ValueError("Dense RAG output must contain 924 rows.")
    if dense.get("completed_questions") != EXPECTED_QUESTIONS:
        raise ValueError("Dense RAG checkpoint does not report 924 completions.")
    result["dense_rag"] = index_rows(
        [
            make_normalized_row(row, row.get("dense_rag", {}), "raw_content")
            for row in dense_rows
        ],
        "dense_rag",
        frozen_questions,
    )

    bm25 = load_json(INPUTS["bm25_rag"])
    if bm25.get("status") != "complete":
        raise ValueError(f"BM25 run is not complete: {bm25.get('status')}")
    bm25_rows = bm25.get("results")
    if not isinstance(bm25_rows, list) or len(bm25_rows) != EXPECTED_QUESTIONS:
        raise ValueError("BM25 output must contain 924 rows.")
    result["bm25_rag"] = index_rows(
        [make_normalized_row(row, row, "answer") for row in bm25_rows],
        "bm25_rag",
        frozen_questions,
    )

    eglr = load_json(INPUTS["eglr_hv"])
    if eglr.get("status") != "complete":
        raise ValueError(f"EGLR-HV source run is not complete: {eglr.get('status')}")
    eglr_rows = eglr.get("results")
    if not isinstance(eglr_rows, list) or len(eglr_rows) != EXPECTED_QUESTIONS:
        raise ValueError("EGLR-HV source must contain 924 rows.")

    eglr_normalized = []
    for row in eglr_rows:
        conditions = row.get("conditions", {})
        condition = conditions.get("eglr_hv") if isinstance(conditions, dict) else None
        if not isinstance(condition, dict):
            raise ValueError(f"EGLR-HV condition missing for {row.get('question_id')}.")
        eglr_normalized.append(
            make_normalized_row(row, condition, "raw_content")
        )

    result["eglr_hv"] = index_rows(
        eglr_normalized,
        "eglr_hv",
        frozen_questions,
    )
    return result


def load_gold_and_corpus(
    question_ids: set[str],
) -> tuple[
    dict[str, list[dict[str, Any]]],
    dict[str, dict[str, Any]],
    dict[tuple[str, int], str],
]:
    schema = load_json(SCHEMA_PATH)
    parsed = load_json(PARSED_PATH)
    corpus = load_json(CORPUS_PATH)

    paragraphs = build_source_paragraph_index(parsed)
    answers_by_question: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for answer in schema.get("ground_truth_answers", []):
        if answer.get("answer_status") != "valid":
            continue
        qid = str(answer.get("question_id"))
        if qid in question_ids:
            validate_gold_answer(answer, paragraphs)
            answers_by_question[qid].append(answer)

    missing = question_ids - set(answers_by_question)
    if missing:
        raise ValueError(
            f"{len(missing)} questions lack valid gold spans; first: {next(iter(missing))}"
        )

    chunks = corpus.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("BM25 corpus has no chunks.")

    chunks_by_id: dict[str, dict[str, Any]] = {}
    for chunk in chunks:
        chunk_id = chunk.get("chunk_id") if isinstance(chunk, dict) else None
        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError("Corpus contains a chunk without a valid ID.")
        if chunk_id in chunks_by_id:
            raise ValueError(f"Duplicate corpus chunk ID: {chunk_id}")
        chunks_by_id[chunk_id] = chunk

    return answers_by_question, chunks_by_id, paragraphs


class BatchedNLIVerifier:
    """Run the existing MNLI model over batches of evidence/claim pairs."""

    def __init__(self, device: str | None, batch_size: int) -> None:
        self.device_name = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(self.device_name)
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL)
        self.model.to(self.device)
        self.model.eval()

        id2label = {
            int(index): str(label).upper()
            for index, label in self.model.config.id2label.items()
        }
        self.label_index: dict[str, int] = {}
        for index, label in id2label.items():
            if label in {"ENTAILMENT", "CONTRADICTION", "NEUTRAL"}:
                self.label_index[label] = index

        required = {"ENTAILMENT", "CONTRADICTION", "NEUTRAL"}
        if not required.issubset(self.label_index):
            raise RuntimeError(
                f"NLI model labels are not the expected three labels: {id2label}"
            )

    @torch.inference_mode()
    def verify_pairs(
        self,
        pairs: list[tuple[str, str]],
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []

        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start : start + self.batch_size]
            premises = [premise for premise, _ in batch]
            hypotheses = [hypothesis for _, hypothesis in batch]

            tokens = self.tokenizer(
                premises,
                hypotheses,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            tokens = {key: value.to(self.device) for key, value in tokens.items()}
            probabilities = torch.softmax(self.model(**tokens).logits, dim=-1)

            for offset, (premise, hypothesis) in enumerate(batch):
                row = probabilities[offset].detach().cpu().tolist()
                scores = {
                    label: float(row[index])
                    for label, index in self.label_index.items()
                }
                label = max(scores, key=scores.get)
                results.append(
                    {
                        "premise": premise,
                        "hypothesis": hypothesis,
                        "label": label,
                        "entailment_score": scores["ENTAILMENT"],
                        "contradiction_score": scores["CONTRADICTION"],
                        "neutral_score": scores["NEUTRAL"],
                    }
                )

        return results


def cited_ids_from_answer(answer: dict[str, Any]) -> list[str]:
    citations = answer.get("cited_evidence_ids")
    if not isinstance(citations, list):
        citations = []

    if not citations:
        for claim in answer.get("atomic_claims", []):
            if isinstance(claim, dict):
                claim_ids = claim.get("cited_evidence_ids", [])
                if isinstance(claim_ids, list):
                    citations.extend(claim_ids)

    unique: list[str] = []
    seen: set[str] = set()
    for citation_id in citations:
        if isinstance(citation_id, str) and citation_id and citation_id not in seen:
            unique.append(citation_id)
            seen.add(citation_id)
    return unique


def is_structured_output_valid(
    answer: dict[str, Any] | None,
    validation: Any,
) -> bool | None:
    if answer is None:
        return None
    if isinstance(validation, dict) and isinstance(validation.get("valid"), bool):
        return validation["valid"]
    return bool(
        isinstance(answer.get("review_summary"), str)
        and isinstance(answer.get("atomic_claims"), list)
        and isinstance(answer.get("cited_evidence_ids"), list)
    )


def evaluate_question_condition(
    condition_name: str,
    row: dict[str, Any],
    gold_answers: list[dict[str, Any]],
    chunks_by_id: dict[str, dict[str, Any]],
    paragraphs: dict[tuple[str, int], str],
    verifier: BatchedNLIVerifier,
    classifier: GroundednessClassifier,
) -> dict[str, Any]:
    answer = parse_answer(row.get("raw_content"))
    zero_shot = condition_name == "zero_shot"
    citation_applicable = not zero_shot and answer is not None
    citation_ids = (
        cited_ids_from_answer(answer)
        if citation_applicable and answer is not None
        else []
    )

    for citation_id in citation_ids:
        if citation_id not in chunks_by_id:
            raise ValueError(
                f"{condition_name} cites unknown evidence {citation_id!r} "
                f"for {row['question_id']}."
            )

    correct_citations = 0
    matched_gold_ids: set[str] = set()

    if citation_applicable:
        for citation_id in citation_ids:
            chunk = chunks_by_id[citation_id]
            if any(
                chunk_overlaps_answer_span(
                    gold,
                    chunk,
                    str(row["document_id"]),
                    paragraphs,
                )
                for gold in gold_answers
            ):
                correct_citations += 1

        for gold in gold_answers:
            if any(
                chunk_overlaps_answer_span(
                    gold,
                    chunks_by_id[citation_id],
                    str(row["document_id"]),
                    paragraphs,
                )
                for citation_id in citation_ids
            ):
                matched_gold_ids.add(str(gold["answer_id"]))

    citation_precision = (
        correct_citations / len(citation_ids)
        if citation_applicable and citation_ids
        else None
    )
    citation_recall = (
        len(matched_gold_ids) / len(gold_answers)
        if citation_applicable
        else None
    )

    claims = answer.get("atomic_claims", []) if answer else []
    if not isinstance(claims, list):
        claims = []

    claim_pairs: list[tuple[str, str]] = []
    claim_pair_indexes: list[list[int]] = []
    claim_texts: list[str] = []

    for claim in claims:
        if not isinstance(claim, dict):
            continue
        claim_text = claim.get("claim")
        if not isinstance(claim_text, str) or not claim_text.strip():
            continue

        claim_texts.append(claim_text)
        indexes: list[int] = []
        claim_ids = claim.get("cited_evidence_ids", [])
        if not isinstance(claim_ids, list):
            claim_ids = []

        for evidence_id in claim_ids:
            if not isinstance(evidence_id, str):
                continue
            chunk = chunks_by_id.get(evidence_id)
            if chunk is None:
                raise ValueError(
                    f"{condition_name} claim cites unknown evidence {evidence_id!r} "
                    f"for {row['question_id']}."
                )
            evidence_text = chunk.get("text")
            if not isinstance(evidence_text, str) or not evidence_text.strip():
                raise ValueError(f"Corpus chunk {evidence_id} has no text.")
            indexes.append(len(claim_pairs))
            claim_pairs.append((evidence_text, claim_text))
        claim_pair_indexes.append(indexes)

    pair_results = verifier.verify_pairs(claim_pairs)
    claim_details: list[dict[str, Any]] = []
    labels: list[str] = []

    for claim_text, indexes in zip(claim_texts, claim_pair_indexes):
        groundedness = classifier.classify_claim(
            [pair_results[index] for index in indexes]
        )
        label = groundedness["groundedness"]
        labels.append(label)
        claim_details.append(
            {
                "claim": claim_text,
                "cited_evidence_count": len(indexes),
                "groundedness": label,
                "reason": groundedness["reason"],
                "max_entailment_score": groundedness["max_entailment_score"],
                "max_contradiction_score": groundedness["max_contradiction_score"],
                "max_neutral_score": groundedness["max_neutral_score"],
            }
        )

    _, label_counts = hallucination_rate(labels)
    denominator = (
        label_counts[SUPPORTED]
        + label_counts[PARTIALLY_SUPPORTED]
        + label_counts[UNSUPPORTED]
    )
    hallucination = (
        label_counts[UNSUPPORTED] / denominator if denominator else None
    )

    latency = row.get("latency_seconds")
    prompt_tokens = row.get("prompt_tokens", 0)
    completion_tokens = row.get("completion_tokens", 0)

    return {
        "condition": condition_name,
        "question_id": row["question_id"],
        "document_id": row["document_id"],
        "question_text": row["question_text"],
        "generation_status": row.get("status"),
        "structured_output_valid": (
            None if zero_shot else is_structured_output_valid(answer, row.get("validation"))
        ),
        "structured_claims_available": bool(claim_texts),
        "citation_metrics_applicable": citation_applicable,
        "generated_citations": len(citation_ids),
        "correct_generated_citations": correct_citations,
        "gold_answers": len(gold_answers) if citation_applicable else None,
        "matched_gold_answers": (
            len(matched_gold_ids) if citation_applicable else None
        ),
        "citation_precision_chunk_overlap": citation_precision,
        "citation_recall_answer_span": citation_recall,
        "claim_count_evaluated": len(claim_details),
        "supported_claims": label_counts[SUPPORTED],
        "partially_supported_claims": label_counts[PARTIALLY_SUPPORTED],
        "unsupported_claims": label_counts[UNSUPPORTED],
        "unverifiable_claims": label_counts[UNVERIFIABLE],
        "hallucination_denominator": denominator,
        "operational_hallucination_rate": hallucination,
        "latency_seconds": latency,
        "prompt_tokens": prompt_tokens if isinstance(prompt_tokens, int) else 0,
        "completion_tokens": (
            completion_tokens if isinstance(completion_tokens, int) else 0
        ),
        "claim_details": claim_details,
    }


def summarize_condition(rows: list[dict[str, Any]]) -> dict[str, Any]:
    citation_rows = [
        row for row in rows if row["citation_metrics_applicable"]
    ]
    generated = sum(row["generated_citations"] for row in citation_rows)
    correct = sum(row["correct_generated_citations"] for row in citation_rows)
    gold = sum(row["gold_answers"] or 0 for row in citation_rows)
    matched = sum(row["matched_gold_answers"] or 0 for row in citation_rows)

    supported = sum(row["supported_claims"] for row in rows)
    partial = sum(row["partially_supported_claims"] for row in rows)
    unsupported = sum(row["unsupported_claims"] for row in rows)
    unverifiable = sum(row["unverifiable_claims"] for row in rows)
    hallucination_denominator = supported + partial + unsupported

    latencies = [
        row["latency_seconds"]
        for row in rows
        if isinstance(row["latency_seconds"], (int, float))
    ]

    return {
        "questions_evaluated": len(rows),
        "successful_answers": sum(
            row["generation_status"] == "success" for row in rows
        ),
        "structured_outputs_valid": sum(
            row["structured_output_valid"] is True for row in rows
        ),
        "citation_evaluable_answers": len(citation_rows),
        "generated_citations": generated,
        "correct_generated_citations": correct,
        "gold_answer_spans": gold,
        "matched_gold_answer_spans": matched,
        "citation_precision_chunk_overlap": correct / generated if generated else None,
        "citation_recall_answer_span": matched / gold if gold else None,
        "supported_claims": supported,
        "partially_supported_claims": partial,
        "unsupported_claims": unsupported,
        "unverifiable_claims": unverifiable,
        "hallucination_denominator": hallucination_denominator,
        "operational_hallucination_rate": (
            unsupported / hallucination_denominator
            if hallucination_denominator
            else None
        ),
        "claims_evaluated": sum(row["claim_count_evaluated"] for row in rows),
        "mean_latency_seconds": mean(latencies) if latencies else None,
        "median_latency_seconds": median(latencies) if latencies else None,
        "prompt_tokens": sum(row["prompt_tokens"] for row in rows),
        "completion_tokens": sum(row["completion_tokens"] for row in rows),
    }


def load_checkpoint(
    question_ids: list[str],
) -> dict[tuple[str, str], dict[str, Any]]:
    expected_meta = {
        "record_type": "metadata",
        "schema_version": SCHEMA_VERSION,
        "question_ids": question_ids,
        "conditions": list(CONDITION_NAMES),
    }

    if not CHECKPOINT_PATH.exists() or CHECKPOINT_PATH.stat().st_size == 0:
        CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with CHECKPOINT_PATH.open("w", encoding="utf-8") as file:
            file.write(json.dumps(expected_meta, ensure_ascii=False) + "\n")
        return {}

    raw = CHECKPOINT_PATH.read_bytes()
    lines = raw.splitlines(keepends=True)
    records: list[dict[str, Any]] = []
    valid_bytes = 0

    for index, line in enumerate(lines):
        try:
            record = json.loads(line.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            if index == len(lines) - 1:
                break  # Ignore a partial final line after an abrupt stop.
            raise ValueError(
                f"Checkpoint has a corrupted record on line {index + 1}."
            )
        if not isinstance(record, dict):
            raise ValueError(f"Checkpoint line {index + 1} is not an object.")
        records.append(record)
        valid_bytes += len(line)

    if valid_bytes < len(raw):
        with CHECKPOINT_PATH.open("r+b") as file:
            file.truncate(valid_bytes)

    if not records or records[0] != expected_meta:
        raise ValueError(
            "Task 5 checkpoint metadata does not match this 924-question run. "
            f"Preserve or rename {CHECKPOINT_PATH} before starting a different run."
        )

    completed: dict[tuple[str, str], dict[str, Any]] = {}
    valid_conditions = set(CONDITION_NAMES)
    valid_ids = set(question_ids)

    for record in records[1:]:
        condition = record.get("condition")
        qid = record.get("question_id")
        if condition not in valid_conditions or qid not in valid_ids:
            raise ValueError(
                f"Invalid checkpoint key: condition={condition!r}, question={qid!r}"
            )
        completed[(condition, qid)] = record

    return completed


def append_checkpoint(record: dict[str, Any]) -> None:
    with CHECKPOINT_PATH.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
        file.flush()


def save_final_outputs(
    completed: dict[tuple[str, str], dict[str, Any]],
    question_ids: list[str],
) -> None:
    ordered = [
        completed[(condition, qid)]
        for condition in CONDITION_NAMES
        for qid in question_ids
    ]

    summaries = {
        condition: summarize_condition(
            [row for row in ordered if row["condition"] == condition]
        )
        for condition in CONDITION_NAMES
    }

    artifact = {
        "schema_version": "phase14-task5-automated-evaluation-v2",
        "phase": 14,
        "task": 5,
        "status": "complete",
        "benchmark": {
            "question_count": EXPECTED_QUESTIONS,
            "split": "frozen held-out test split; shared 924-question subset",
            "all_conditions_aligned": True,
        },
        "conditions": list(CONDITION_NAMES),
        "evaluation_method": {
            "citation_precision": (
                "Generated citation chunks overlapping at least one valid gold "
                "answer span divided by generated citation chunks."
            ),
            "citation_recall": (
                "Valid gold answer spans overlapped by at least one cited chunk "
                "divided by valid gold answer spans; distinct from retrieval recall."
            ),
            "hallucination_rate": (
                "Unsupported divided by Supported + Partially Supported + "
                "Unsupported automated NLI claim labels; Unverifiable is excluded."
            ),
            "nli_model": NLI_MODEL,
            "nli_thresholds": {
                "entailment": ENTAILMENT_THRESHOLD,
                "contradiction": CONTRADICTION_THRESHOLD,
            },
            "nli_caveat": (
                "NLI scores are model outputs, not calibrated legal confidence; "
                "labels are automated, not human-rated."
            ),
            "zero_shot_caveat": (
                "Zero-shot answers have no structured claims/citations; those "
                "metrics are not applicable, not zero."
            ),
        },
        "summary": summaries,
        "per_question": ordered,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    fields = [
        "condition",
        "question_id",
        "document_id",
        "generation_status",
        "structured_output_valid",
        "structured_claims_available",
        "citation_metrics_applicable",
        "generated_citations",
        "correct_generated_citations",
        "gold_answers",
        "matched_gold_answers",
        "citation_precision_chunk_overlap",
        "citation_recall_answer_span",
        "claim_count_evaluated",
        "supported_claims",
        "partially_supported_claims",
        "unsupported_claims",
        "unverifiable_claims",
        "hallucination_denominator",
        "operational_hallucination_rate",
        "latency_seconds",
        "prompt_tokens",
        "completion_tokens",
    ]
    with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in ordered:
            writer.writerow({field: row.get(field) for field in fields})


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Checkpointed automated evaluation of the Phase 14 frozen split."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate inputs and gold spans without NLI inference.",
    )
    mode.add_argument(
        "--run",
        action="store_true",
        help="Run batched local NLI evaluation and save resumable progress.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")

    frozen = load_frozen_evaluation_questions()
    conditions = load_all_conditions(frozen)
    question_ids = list(frozen)
    answers_by_question, chunks_by_id, paragraphs = load_gold_and_corpus(
        set(question_ids)
    )

    print("AUTOMATED EVALUATION")
    print(f"Frozen questions validated: {len(question_ids)}")
    print("Conditions aligned: zero-shot, Dense RAG, BM25 RAG, EGLR-HV")
    print(f"Questions with valid gold spans: {len(answers_by_question)}")
    print(f"Evidence chunks loaded: {len(chunks_by_id)}")

    if args.validate_only:
        print("Input and gold-span validation: PASS")
        print("No API calls or NLI inference were performed.")
        return

    completed = load_checkpoint(question_ids)
    total = len(CONDITION_NAMES) * len(question_ids)
    print(f"Checkpointed condition/question results: {len(completed)}/{total}")

    missing_count = total - len(completed)
    verifier = (
        BatchedNLIVerifier(args.device, args.batch_size)
        if missing_count
        else None
    )
    classifier = GroundednessClassifier(
        entailment_threshold=ENTAILMENT_THRESHOLD,
        contradiction_threshold=CONTRADICTION_THRESHOLD,
    )

    for condition_name in CONDITION_NAMES:
        condition_rows = conditions[condition_name]
        condition_completed = sum(
            key[0] == condition_name for key in completed
        )
        print(
            f"\nEvaluating {condition_name} "
            f"({condition_completed}/{EXPECTED_QUESTIONS} already checkpointed)"
        )

        for index, qid in enumerate(question_ids, start=1):
            key = (condition_name, qid)
            if key in completed:
                continue

            row = condition_rows[qid]
            result = evaluate_question_condition(
                condition_name=condition_name,
                row=row,
                gold_answers=answers_by_question[qid],
                chunks_by_id=chunks_by_id,
                paragraphs=paragraphs,
                verifier=verifier,  # type: ignore[arg-type]
                classifier=classifier,
            )
            append_checkpoint(result)
            completed[key] = result

            done_for_condition = sum(
                saved_key[0] == condition_name for saved_key in completed
            )
            if done_for_condition % 25 == 0 or done_for_condition == EXPECTED_QUESTIONS:
                print(
                    f"  {condition_name}: "
                    f"{done_for_condition}/{EXPECTED_QUESTIONS} checkpointed"
                )

    if len(completed) != total:
        raise RuntimeError(
            f"Evaluation incomplete: {len(completed)}/{total} results checkpointed."
        )

    save_final_outputs(completed, question_ids)

    print("\nAGGREGATE RESULTS")
    for condition_name in CONDITION_NAMES:
        summary = summarize_condition(
            [
                completed[(condition_name, qid)]
                for qid in question_ids
            ]
        )
        print(f"\n{condition_name}:")
        print(
            f"  Answers: {summary['successful_answers']}/"
            f"{summary['questions_evaluated']}"
        )
        print(f"  Claims evaluated: {summary['claims_evaluated']}")
        precision = summary["citation_precision_chunk_overlap"]
        recall = summary["citation_recall_answer_span"]
        rate = summary["operational_hallucination_rate"]
        print(
            "  Citation precision (chunk overlap): "
            f"{precision:.4f}" if precision is not None
            else "  Citation precision (chunk overlap): N/A"
        )
        print(
            "  Citation recall (gold answer spans): "
            f"{recall:.4f}" if recall is not None
            else "  Citation recall (gold answer spans): N/A"
        )
        print(
            "  Operational hallucination rate: "
            f"{rate:.4f}" if rate is not None
            else "  Operational hallucination rate: N/A"
        )

    print(f"\nJSON output: {OUTPUT_JSON}")
    print(f"CSV output: {OUTPUT_CSV}")
    print(f"Resume checkpoint: {CHECKPOINT_PATH}")
    print("No generation API calls were made.")
    print("PHASE 14 TASK 5: PASS")


if __name__ == "__main__":
    main()