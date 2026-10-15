"""Phase 11 Task 3 verification."""

from pathlib import Path
import json

from src.verification.metrics import (
    EvidenceSpan,
    SUPPORTED,
    PARTIALLY_SUPPORTED,
    UNSUPPORTED,
    UNVERIFIABLE,
    citation_precision,
    citation_recall,
    hallucination_rate,
    load_benchmark_gold,
    metrics_to_dict,
    validate_answer_citation_alignment,
)


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "outputs" / "benchmark_schema.json"
OUTPUT = ROOT / "outputs" / "phase11_task3_metrics.json"


def main() -> None:
    print()
    print("=" * 70)
    print("PHASE 11 TASK 3 — VERIFICATION METRICS")
    print("=" * 70)

    # ---------------------------------------------------------------
    # 1. Load benchmark
    # ---------------------------------------------------------------
    print()
    print("1. Loading EGLR-Bench ground truth...")

    answers, citations = load_benchmark_gold(
        BENCHMARK
    )

    print(f"Ground-truth answers: {len(answers)}")
    print(f"Gold citations: {len(citations)}")

    assert len(answers) == 13823
    assert len(citations) == 13823

    print("Benchmark record counts: PASS")

    # ---------------------------------------------------------------
    # 2. Validate answer/citation alignment
    # ---------------------------------------------------------------
    print()
    print("2. Validating answer ↔ citation alignment...")

    alignment = validate_answer_citation_alignment(
        answers,
        citations,
    )

    print(
        f"Alignment: {alignment['aligned']}"
    )
    print(
        f"Records checked: {alignment['answer_count']}"
    )
    print(
        f"Mismatches: {alignment['mismatch_count']}"
    )

    assert alignment["aligned"], (
        "Benchmark answer/citation alignment failed."
    )

    print(
        "Gold answer/citation alignment: PASS"
    )

    # ---------------------------------------------------------------
    # 3. Citation metric unit tests
    # ---------------------------------------------------------------
    print()
    print("3. Testing citation precision/recall...")

    gold = [
        EvidenceSpan(
            document_id="doc-A",
            char_start=100,
            char_end=200,
            source_id="gold-1",
        ),
        EvidenceSpan(
            document_id="doc-A",
            char_start=300,
            char_end=400,
            source_id="gold-2",
        ),
    ]

    generated = [
        EvidenceSpan(
            document_id="doc-A",
            char_start=120,
            char_end=180,
            source_id="generated-1",
        ),
        EvidenceSpan(
            document_id="doc-A",
            char_start=500,
            char_end=600,
            source_id="generated-2",
        ),
    ]

    precision, correct, total = citation_precision(
        generated,
        gold,
    )

    recall, matched, gold_total = citation_recall(
        generated,
        gold,
    )

    assert precision == 0.5
    assert correct == 1
    assert total == 2

    assert recall == 0.5
    assert matched == 1
    assert gold_total == 2

    print(
        f"Citation Precision: {precision:.3f}"
    )
    print(
        f"Citation Recall: {recall:.3f}"
    )
    print("Citation precision/recall logic: PASS")

    # ---------------------------------------------------------------
    # 4. Cross-document protection
    # ---------------------------------------------------------------
    print()
    print("4. Testing cross-document mismatch protection...")

    wrong_document = [
        EvidenceSpan(
            document_id="doc-B",
            char_start=120,
            char_end=180,
        )
    ]

    precision, _, _ = citation_precision(
        wrong_document,
        gold,
    )

    recall, _, _ = citation_recall(
        wrong_document,
        gold,
    )

    assert precision == 0.0
    assert recall == 0.0

    print("Cross-document protection: PASS")

    # ---------------------------------------------------------------
    # 5. Hallucination metric
    # ---------------------------------------------------------------
    print()
    print("5. Testing hallucination-rate policy...")

    labels = [
        SUPPORTED,
        SUPPORTED,
        PARTIALLY_SUPPORTED,
        UNSUPPORTED,
        UNVERIFIABLE,
    ]

    rate, counts = hallucination_rate(labels)

    # 1 unsupported / 4 eligible claims = 0.25
    assert rate == 0.25
    assert counts[SUPPORTED] == 2
    assert counts[PARTIALLY_SUPPORTED] == 1
    assert counts[UNSUPPORTED] == 1
    assert counts[UNVERIFIABLE] == 1

    print(
        f"Hallucination Rate: {rate:.3f}"
    )
    print(
        "Unverifiable claims excluded from denominator: PASS"
    )
    print(
        "Partially Supported claims tracked separately: PASS"
    )

    # ---------------------------------------------------------------
    # 6. Real benchmark gold-span conversion
    # ---------------------------------------------------------------
    print()
    print("6. Converting benchmark citations to evidence spans...")

    gold_spans = [
        EvidenceSpan(
            document_id=row["document_id"],
            char_start=row["char_start"],
            char_end=row["char_end"],
            source_id=row["citation_id"],
        )
        for row in citations
    ]

    assert len(gold_spans) == 13823

    print(
        f"Gold evidence spans loaded: {len(gold_spans)}"
    )
    print("Gold evidence conversion: PASS")

    # ---------------------------------------------------------------
    # 7. Deterministic self-match sanity check
    # ---------------------------------------------------------------
    print()
    print("7. Running deterministic gold self-match...")

    self_precision, _, _ = citation_precision(
        gold_spans,
        gold_spans,
    )

    self_recall, _, _ = citation_recall(
        gold_spans,
        gold_spans,
    )

    assert self_precision == 1.0
    assert self_recall == 1.0

    print(
        f"Gold self-match precision: {self_precision:.3f}"
    )
    print(
        f"Gold self-match recall: {self_recall:.3f}"
    )
    print("Gold self-match: PASS")

    # ---------------------------------------------------------------
    # 8. Save machine-readable metric specification/result
    # ---------------------------------------------------------------
    result = {
        "schema_version": "phase11-task3-metrics-v1",
        "benchmark": "EGLR-Bench",
        "benchmark_file": str(
            BENCHMARK.relative_to(ROOT)
        ),
        "ground_truth": {
            "answers": len(answers),
            "citations": len(citations),
            "answer_citation_alignment": alignment,
        },
        "metric_definitions": {
            "citation_precision": (
                "Correct generated evidence citations divided "
                "by all generated evidence citations."
            ),
            "citation_recall": (
                "Gold evidence spans matched by generated "
                "citations divided by all gold evidence spans."
            ),
            "hallucination_rate": (
                "Unsupported claims divided by claims eligible "
                "for support verification; Unverifiable claims "
                "are excluded and Partially Supported claims are "
                "reported separately."
            ),
        },
        "sanity_check": {
            "gold_self_match_precision": self_precision,
            "gold_self_match_recall": self_recall,
        },
        "status": "PASS",
    }

    OUTPUT.write_text(
        json.dumps(
            result,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print(f"Output: {OUTPUT}")
    print()
    print("=" * 70)
    print("FINAL RESULT: PHASE 11 TASK 3 — PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()
