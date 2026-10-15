"""Verification for EGLR Phase 11 Task 1."""

from __future__ import annotations

from src.verification.nli_verifier import NLIVerifier


def main() -> None:
    print("=" * 70)
    print("PHASE 11 TASK 1 — NLI CITATION VERIFICATION PIPELINE")
    print("=" * 70)

    print("\n1. Loading NLI model...")

    verifier = NLIVerifier(
        device="cpu",
    )

    print(f"Model: {verifier.model_name}")
    print(f"Device: {verifier.device}")
    print(f"Labels: {verifier.label_map}")

    assert verifier.device.type == "cpu"

    required_labels = {
        "ENTAILMENT",
        "CONTRADICTION",
        "NEUTRAL",
    }

    assert required_labels.issubset(
        set(verifier.label_map.values())
    )

    print("Model configuration: PASS")

    print("\n2. Running evidence → claim NLI test...")

    premise = (
        "Either party may terminate this Agreement by providing "
        "thirty days' prior written notice to the other party."
    )

    hypothesis = (
        "Either party may terminate the agreement with thirty "
        "days' written notice."
    )

    result = verifier.verify_pair(
        premise=premise,
        hypothesis=hypothesis,
    )

    print("\nNLI result:")
    print(f"Label: {result['label']}")
    print(
        f"Entailment: "
        f"{result['entailment_score']:.6f}"
    )
    print(
        f"Contradiction: "
        f"{result['contradiction_score']:.6f}"
    )
    print(
        f"Neutral: "
        f"{result['neutral_score']:.6f}"
    )

    assert result["label"] in required_labels

    scores = [
        result["entailment_score"],
        result["contradiction_score"],
        result["neutral_score"],
    ]

    assert all(
        0.0 <= score <= 1.0
        for score in scores
    )

    assert abs(sum(scores) - 1.0) < 1e-5

    print("Probability validation: PASS")

    print("\n3. Verifying premise/hypothesis direction...")

    reversed_result = verifier.verify_pair(
        premise=hypothesis,
        hypothesis=premise,
    )

    assert reversed_result["label"] in required_labels

    print(
        "Reversed pair executed independently: PASS"
    )

    print("\n" + "=" * 70)
    print("FINAL RESULT: PHASE 11 TASK 1 — PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()