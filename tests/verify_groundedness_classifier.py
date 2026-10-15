"""Verification for EGLR Phase 11 Task 2."""

from __future__ import annotations

from src.verification.groundedness_classifier import (
    Groundedness,
    GroundednessClassifier,
)


def nli_result(
    entailment: float,
    contradiction: float,
    neutral: float,
) -> dict[str, float]:
    """Create a controlled NLI result for testing."""
    return {
        "entailment_score": entailment,
        "contradiction_score": contradiction,
        "neutral_score": neutral,
    }


def main() -> None:
    print("=" * 70)
    print("PHASE 11 TASK 2 — GROUNDEDNESS CLASSIFICATION")
    print("=" * 70)

    classifier = GroundednessClassifier(
        entailment_threshold=0.50,
        contradiction_threshold=0.50,
    )

    print("\n1. Classifier configuration...")

    assert classifier.entailment_threshold == 0.50
    assert classifier.contradiction_threshold == 0.50

    print("Threshold configuration: PASS")

    print("\n2. Supported claim test...")

    supported = classifier.classify(
        [
            nli_result(
                entailment=0.92,
                contradiction=0.03,
                neutral=0.05,
            )
        ]
    )

    print(supported.as_dict())

    assert (
        supported.groundedness
        == Groundedness.SUPPORTED
    )

    print("Supported classification: PASS")

    print("\n3. Partially supported claim test...")

    partially_supported = classifier.classify(
        [
            nli_result(
                entailment=0.88,
                contradiction=0.04,
                neutral=0.08,
            ),
            nli_result(
                entailment=0.05,
                contradiction=0.86,
                neutral=0.09,
            ),
        ]
    )

    print(partially_supported.as_dict())

    assert (
        partially_supported.groundedness
        == Groundedness.PARTIALLY_SUPPORTED
    )

    assert (
        partially_supported.supporting_evidence_count
        == 1
    )

    assert (
        partially_supported.contradictory_evidence_count
        == 1
    )

    print("Partially supported classification: PASS")

    print("\n4. Unsupported claim test...")

    unsupported = classifier.classify(
        [
            nli_result(
                entailment=0.04,
                contradiction=0.91,
                neutral=0.05,
            )
        ]
    )

    print(unsupported.as_dict())

    assert (
        unsupported.groundedness
        == Groundedness.UNSUPPORTED
    )

    print("Unsupported classification: PASS")

    print("\n5. Unverifiable claim — no evidence...")

    no_evidence = classifier.classify([])

    print(no_evidence.as_dict())

    assert (
        no_evidence.groundedness
        == Groundedness.UNVERIFIABLE
    )

    assert no_evidence.evidence_count == 0

    print("No-evidence classification: PASS")

    print("\n6. Unverifiable claim — neutral evidence...")

    neutral_only = classifier.classify(
        [
            nli_result(
                entailment=0.12,
                contradiction=0.10,
                neutral=0.78,
            )
        ]
    )

    print(neutral_only.as_dict())

    assert (
        neutral_only.groundedness
        == Groundedness.UNVERIFIABLE
    )

    print("Neutral-only classification: PASS")

    print("\n7. Score validation...")

    try:
        classifier.classify(
            [
                nli_result(
                    entailment=1.20,
                    contradiction=0.10,
                    neutral=-0.30,
                )
            ]
        )
    except ValueError:
        print("Invalid score rejection: PASS")
    else:
        raise AssertionError(
            "Invalid NLI scores were not rejected."
        )

    print("\n8. JSON-serializable output...")

    result = supported.as_dict()

    assert isinstance(result, dict)
    assert result["groundedness"] == "Supported"
    assert "reason" in result
    assert "max_entailment_score" in result
    assert "max_contradiction_score" in result
    assert "max_neutral_score" in result
    assert "evidence_count" in result

    print("Machine-readable result: PASS")

    print("\n" + "=" * 70)
    print("FINAL RESULT: PHASE 11 TASK 2 — PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()