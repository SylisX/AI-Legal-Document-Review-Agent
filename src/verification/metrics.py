
"""Phase 11 Task 3 verification metrics.

Computes citation precision, citation recall, and hallucination rate
against the frozen EGLR-Bench gold evidence spans.

This module intentionally does not use NLI predictions as ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence
import json


SUPPORTED = "Supported"
PARTIALLY_SUPPORTED = "Partially Supported"
UNSUPPORTED = "Unsupported"
UNVERIFIABLE = "Unverifiable"


@dataclass(frozen=True)
class EvidenceSpan:
    """Character-level evidence span in a source document."""

    document_id: str
    char_start: int
    char_end: int
    source_id: str | None = None


@dataclass(frozen=True)
class VerificationMetrics:
    """Citation and hallucination metrics."""

    citation_precision: float
    citation_recall: float
    hallucination_rate: float

    generated_citations: int
    correct_generated_citations: int
    gold_citations: int
    matched_gold_citations: int

    total_claims: int
    supported_claims: int
    partially_supported_claims: int
    unsupported_claims: int
    unverifiable_claims: int
    hallucination_denominator: int


def spans_overlap(
    left: EvidenceSpan,
    right: EvidenceSpan,
) -> bool:
    """Return True when two evidence spans overlap in the same document."""

    if left.document_id != right.document_id:
        return False

    if left.char_start > left.char_end:
        raise ValueError("left char_start must not exceed char_end.")

    if right.char_start > right.char_end:
        raise ValueError("right char_start must not exceed char_end.")

    return (
        max(left.char_start, right.char_start)
        < min(left.char_end, right.char_end)
    )


def load_benchmark_gold(
    path: str | Path,
) -> tuple[list[dict], list[dict]]:
    """Load and validate the benchmark's answer/citation records."""

    benchmark_path = Path(path)

    if not benchmark_path.exists():
        raise FileNotFoundError(
            f"Benchmark schema not found: {benchmark_path}"
        )

    data = json.loads(
        benchmark_path.read_text(encoding="utf-8")
    )

    answers = data.get("ground_truth_answers")
    citations = data.get("citations")

    if not isinstance(answers, list):
        raise ValueError(
            "ground_truth_answers must be a list."
        )

    if not isinstance(citations, list):
        raise ValueError(
            "citations must be a list."
        )

    if len(answers) != len(citations):
        raise ValueError(
            "Ground-truth answer/citation counts differ: "
            f"{len(answers)} != {len(citations)}."
        )

    return answers, citations


def validate_answer_citation_alignment(
    answers: Sequence[Mapping],
    citations: Sequence[Mapping],
) -> dict:
    """Validate the positional answer-to-citation relationship.

    The benchmark stores one citation record for every gold answer.
    The citation's span must match its corresponding answer span.
    """

    if len(answers) != len(citations):
        raise ValueError(
            "Answer/citation counts must be identical."
        )

    mismatches: list[dict] = []

    for index, (answer, citation) in enumerate(
        zip(answers, citations)
    ):
        fields = (
            "document_id",
            "clause_span_id",
            "char_start",
            "char_end",
            "paragraph_index",
        )

        field_mismatches = {}

        for field in fields:
            if answer.get(field) != citation.get(field):
                field_mismatches[field] = {
                    "answer": answer.get(field),
                    "citation": citation.get(field),
                }

        if field_mismatches:
            mismatches.append(
                {
                    "index": index,
                    "answer_id": answer.get("answer_id"),
                    "citation_id": citation.get("citation_id"),
                    "mismatches": field_mismatches,
                }
            )

    return {
        "aligned": len(mismatches) == 0,
        "answer_count": len(answers),
        "citation_count": len(citations),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:20],
    }


def citation_precision(
    generated_citations: Iterable[EvidenceSpan],
    gold_citations: Sequence[EvidenceSpan],
) -> tuple[float, int, int]:
    """Calculate citation precision.

    Numerator:
        generated citations that overlap at least one gold span.

    Denominator:
        all generated citations.
    """

    generated = list(generated_citations)

    if not generated:
        return 0.0, 0, 0

    correct = sum(
        any(
            spans_overlap(candidate, gold)
            for gold in gold_citations
        )
        for candidate in generated
    )

    return correct / len(generated), correct, len(generated)


def citation_recall(
    generated_citations: Iterable[EvidenceSpan],
    gold_citations: Sequence[EvidenceSpan],
) -> tuple[float, int, int]:
    """Calculate citation recall.

    Numerator:
        gold spans matched by at least one generated citation.

    Denominator:
        all gold spans.
    """

    generated = list(generated_citations)

    if not gold_citations:
        return 0.0, 0, 0

    matched = sum(
        any(
            spans_overlap(candidate, gold)
            for candidate in generated
        )
        for gold in gold_citations
    )

    return matched / len(gold_citations), matched, len(gold_citations)


def hallucination_rate(
    groundedness_labels: Iterable[str],
) -> tuple[float, dict]:
    """Calculate operational hallucination rate.

    Unsupported claims are hallucinations.

    Unverifiable claims are excluded from the denominator because
    absence of verification is not equivalent to evidence of
    unsupportedness.

    Partially Supported claims are tracked separately.
    """

    labels = list(groundedness_labels)

    counts = {
        SUPPORTED: 0,
        PARTIALLY_SUPPORTED: 0,
        UNSUPPORTED: 0,
        UNVERIFIABLE: 0,
    }

    for label in labels:
        if label not in counts:
            raise ValueError(
                f"Unknown groundedness label: {label!r}"
            )
        counts[label] += 1

    denominator = (
        counts[SUPPORTED]
        + counts[PARTIALLY_SUPPORTED]
        + counts[UNSUPPORTED]
    )

    rate = (
        counts[UNSUPPORTED] / denominator
        if denominator
        else 0.0
    )

    return rate, counts


def calculate_metrics(
    generated_citations: Iterable[EvidenceSpan],
    gold_citations: Sequence[EvidenceSpan],
    groundedness_labels: Iterable[str],
) -> VerificationMetrics:
    """Calculate all Phase 11 Task 3 metrics."""

    precision, correct_generated, generated_count = (
        citation_precision(
            generated_citations,
            gold_citations,
        )
    )

    # Re-materialize because the precision/recall functions accept
    # general iterables.
    generated = list(generated_citations)

    recall, matched_gold, gold_count = citation_recall(
        generated,
        gold_citations,
    )

    hallucination, counts = hallucination_rate(
        groundedness_labels
    )

    return VerificationMetrics(
        citation_precision=precision,
        citation_recall=recall,
        hallucination_rate=hallucination,
        generated_citations=generated_count,
        correct_generated_citations=correct_generated,
        gold_citations=gold_count,
        matched_gold_citations=matched_gold,
        total_claims=sum(counts.values()),
        supported_claims=counts[SUPPORTED],
        partially_supported_claims=counts[
            PARTIALLY_SUPPORTED
        ],
        unsupported_claims=counts[UNSUPPORTED],
        unverifiable_claims=counts[UNVERIFIABLE],
        hallucination_denominator=(
            counts[SUPPORTED]
            + counts[PARTIALLY_SUPPORTED]
            + counts[UNSUPPORTED]
        ),
    )


def metrics_to_dict(
    metrics: VerificationMetrics,
) -> dict:
    """Convert metrics to a JSON-serializable dictionary."""

    return {
        "citation_precision": metrics.citation_precision,
        "citation_recall": metrics.citation_recall,
        "hallucination_rate": metrics.hallucination_rate,
        "counts": {
            "generated_citations": metrics.generated_citations,
            "correct_generated_citations": (
                metrics.correct_generated_citations
            ),
            "gold_citations": metrics.gold_citations,
            "matched_gold_citations": (
                metrics.matched_gold_citations
            ),
            "total_claims": metrics.total_claims,
            "supported_claims": metrics.supported_claims,
            "partially_supported_claims": (
                metrics.partially_supported_claims
            ),
            "unsupported_claims": (
                metrics.unsupported_claims
            ),
            "unverifiable_claims": (
                metrics.unverifiable_claims
            ),
            "hallucination_denominator": (
                metrics.hallucination_denominator
            ),
        },
    }