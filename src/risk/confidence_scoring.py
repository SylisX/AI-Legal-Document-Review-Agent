"""Phase 12 Task 2: attach an NLI score to its exact claim and evidence."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import ConfigDict, Field, ValidationError

from src.risk.explainable_review import (
    RiskExplanation,
    RiskSeverity,
    build_risk_explanation,
)
from src.verification.groundedness_classifier import GroundednessClassifier
from src.verification.nli_verifier import NLIVerifier


NliLabel = Literal["ENTAILMENT", "CONTRADICTION", "NEUTRAL"]


class ConfidenceScoredRiskExplanation(RiskExplanation):
    """Task 1 explanation with its NLI comparison and score recorded."""

    model_config = ConfigDict(extra="forbid")

    confidence_score: float = Field(ge=0.0, le=1.0)
    confidence_source: Literal[
        "maximum NLI entailment probability"
    ] = "maximum NLI entailment probability"

    nli_label: NliLabel | None = None
    nli_premise: str | None = None
    nli_hypothesis: str | None = None


def attach_nli_confidence(
    explanation: RiskExplanation,
    nli_results: list[dict[str, Any]],
) -> ConfidenceScoredRiskExplanation:
    """Attach the score only when its NLI pair matches the explanation."""
    if not isinstance(explanation, RiskExplanation):
        raise TypeError("explanation must be a RiskExplanation object.")

    if not isinstance(nli_results, list):
        raise TypeError("nli_results must be a list.")

    if len(nli_results) > 1:
        raise ValueError(
            "This Task 2 object records one claim-evidence comparison. "
            "Provide exactly one NLI result or an empty list."
        )

    groundedness = GroundednessClassifier().classify(nli_results)

    nli_fields: dict[str, Any] = {
        "nli_label": None,
        "nli_premise": None,
        "nli_hypothesis": None,
    }

    if nli_results:
        result = nli_results[0]

        if not isinstance(result, dict):
            raise TypeError("Each NLI result must be a dictionary.")

        premise = result.get("premise")
        hypothesis = result.get("hypothesis")
        label = result.get("label")

        if not isinstance(premise, str) or not isinstance(hypothesis, str):
            raise ValueError(
                "NLI result must contain string premise and hypothesis."
            )

        if not isinstance(label, str) or label.upper() not in {
            "ENTAILMENT",
            "CONTRADICTION",
            "NEUTRAL",
        }:
            raise ValueError("NLI result has an unsupported label.")

        if explanation.claim_text is None:
            raise ValueError(
                "A claim-linked explanation is required for Task 2."
            )

        if premise.strip() != explanation.source_clause_text.strip():
            raise ValueError(
                "NLI premise does not match the explanation's source clause."
            )

        if hypothesis.strip() != explanation.claim_text.strip():
            raise ValueError(
                "NLI hypothesis does not match the linked claim text."
            )

        nli_fields = {
            "nli_label": label.upper(),
            "nli_premise": premise.strip(),
            "nli_hypothesis": hypothesis.strip(),
        }

    return ConfidenceScoredRiskExplanation(
        **explanation.model_dump(),
        confidence_score=groundedness.max_entailment_score,
        **nli_fields,
    )


def run_task2_demo() -> dict[str, Any]:
    """Run real NLI inference for a Task 1 claim and its clause."""
    clause = (
        "Either party may terminate this Agreement upon "
        "thirty (30) days' written notice."
    )
    claim = (
        "Either party may terminate the agreement after written notice."
    )

    claim_citation_row = {
        "claim_id": "claim_demo_001",
        "claim_text": claim,
        "source_text": claim,
        "citations": [
            {
                "raw_tag": "[Clause 4]",
                "citation_type": "clause",
                "reference": "4",
                "candidate_chunk_ids": ["chunk_demo_001"],
                "match_method": "structural_identifier",
                "status": "resolved",
            }
        ],
    }

    task1_explanation = build_risk_explanation(
        risk_category="Termination For Convenience",
        severity=RiskSeverity.UNCLASSIFIED,
        explanation=(
            "The clause permits termination after notice without "
            "stating breach as a condition."
        ),
        source_clause_text=clause,
        verbatim_text="Either party may terminate this Agreement",
        claim_citation_row=claim_citation_row,
    )

    print("Loading NLI model: FacebookAI/roberta-large-mnli")
    verifier = NLIVerifier(device="cpu")
    print("NLI model loading: PASS")

    nli_result = verifier.predict(
        premise=task1_explanation.source_clause_text,
        hypothesis=task1_explanation.claim_text,
    ).as_dict()

    scored_explanation = attach_nli_confidence(
        task1_explanation,
        [nli_result],
    )

    expected_score = GroundednessClassifier().classify(
        [nli_result]
    ).max_entailment_score

    if scored_explanation.confidence_score != expected_score:
        raise AssertionError(
            "Attached score does not match the classifier output."
        )

    if scored_explanation.nli_premise != task1_explanation.source_clause_text:
        raise AssertionError("The NLI premise was not preserved.")
    if scored_explanation.nli_hypothesis != task1_explanation.claim_text:
        raise AssertionError("The NLI hypothesis was not preserved.")

    try:
        mismatched_result = dict(nli_result)
        mismatched_result["hypothesis"] = "A different claim."
        attach_nli_confidence(task1_explanation, [mismatched_result])
    except ValueError:
        mismatched_pair_rejected = True
    else:
        raise AssertionError("A mismatched NLI claim was accepted.")

    no_evidence_result = attach_nli_confidence(
        task1_explanation,
        [],
    )
    if no_evidence_result.confidence_score != 0.0:
        raise AssertionError("No evidence should produce a zero score.")
    if no_evidence_result.nli_label is not None:
        raise AssertionError("No-evidence output should not have an NLI label.")

    try:
        ConfidenceScoredRiskExplanation(
            **task1_explanation.model_dump(),
            confidence_score=1.1,
        )
    except ValidationError:
        out_of_range_rejected = True
    else:
        raise AssertionError("An out-of-range score was accepted.")

    serialized = scored_explanation.model_dump_json(indent=2)
    decoded = json.loads(serialized)

    print("Actual NLI inference: PASS")
    print(f"NLI label: {nli_result['label']}")
    print(
        "NLI entailment probability: "
        f"{nli_result['entailment_score']:.3f}"
    )
    print("NLI premise matches linked clause: PASS")
    print("NLI hypothesis matches linked claim: PASS")
    print("Confidence score matches classifier output: PASS")
    print(f"Mismatched NLI pair rejected: {'PASS' if mismatched_pair_rejected else 'FAIL'}")
    print("No-evidence score handled as zero: PASS")
    print(f"Out-of-range score rejected: {'PASS' if out_of_range_rejected else 'FAIL'}")
    print(
        "Score meaning: NLI entailment probability; "
        "not calibrated legal confidence."
    )
    print("Machine-readable object:")
    print(serialized)
    print("PHASE 12 TASK 2: PASS")

    return decoded


if __name__ == "__main__":
    run_task2_demo()