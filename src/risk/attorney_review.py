"""Phase 12 Task 3: recommend human review for evidence edge cases."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import ConfigDict, Field, model_validator

from src.risk.confidence_scoring import (
    ConfidenceScoredRiskExplanation,
    attach_nli_confidence,
)
from src.risk.explainable_review import (
    RiskExplanation,
    RiskSeverity,
    build_risk_explanation,
)
from src.verification.groundedness_classifier import (
    Groundedness,
    GroundednessClassifier,
)


REVIEW_TAG = "Human Attorney Review Recommended"

CitationStatus = Literal[
    "no_citation",
    "all_resolved",
    "partially_resolved",
    "unresolved",
]


class AttorneyReviewAssessment(ConfidenceScoredRiskExplanation):
    """Risk explanation with groundedness and a review recommendation."""

    model_config = ConfigDict(extra="forbid")

    groundedness: Groundedness
    human_review_recommended: bool
    review_tag: Literal["Human Attorney Review Recommended"] | None
    review_reasons: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def recommendation_fields_must_agree(
        self,
    ) -> "AttorneyReviewAssessment":
        """Keep recommendation flag, tag, and reasons consistent."""
        if self.citation_status is None:
            raise ValueError(
                "An attorney-review assessment requires a claim citation status."
            )

        has_tag = self.review_tag == REVIEW_TAG

        if self.human_review_recommended != has_tag:
            raise ValueError(
                "The recommendation flag and review tag must agree."
            )

        if self.human_review_recommended != bool(self.review_reasons):
            raise ValueError(
                "Review reasons must be present exactly when review is recommended."
            )

        return self


def assess_attorney_review(
    explanation: RiskExplanation,
    nli_results: list[dict[str, Any]],
) -> AttorneyReviewAssessment:
    """Recommend review from groundedness and citation-mapping status."""
    if explanation.claim_text is None or explanation.citation_status is None:
        raise ValueError(
            "A Task 1 explanation linked to a claim and citation record is required."
        )

    if not isinstance(nli_results, list):
        raise TypeError("nli_results must be a list.")

    for index, result in enumerate(nli_results):
        if not isinstance(result, dict):
            raise TypeError(f"NLI result {index} must be a dictionary.")

        if result.get("hypothesis", "").strip() != explanation.claim_text.strip():
            raise ValueError(
                f"NLI result {index} does not match the linked claim."
            )

        premise = result.get("premise")
        if not isinstance(premise, str) or not premise.strip():
            raise ValueError(
                f"NLI result {index} must include its evidence premise."
            )

    groundedness_result = GroundednessClassifier().classify(nli_results)

    # Task 2 stores one exact claim-evidence pair. For multiple comparisons,
    # attach the maximum entailment score from its best evidence pair.
    if nli_results:
        best_result = max(
            nli_results,
            key=lambda item: float(item["entailment_score"]),
        )
        confidence_scored = attach_nli_confidence(
            explanation,
            [best_result],
        )
    else:
        confidence_scored = attach_nli_confidence(explanation, [])

    review_reasons: list[str] = []

    if groundedness_result.groundedness != Groundedness.SUPPORTED:
        review_reasons.append(
            "Groundedness is "
            f"{groundedness_result.groundedness.value}: "
            f"{groundedness_result.reason}"
        )

    if explanation.citation_status != "all_resolved":
        review_reasons.append(
            f"Citation mapping status is {explanation.citation_status}."
        )

    recommended = bool(review_reasons)

    return AttorneyReviewAssessment(
        **confidence_scored.model_dump(),
        groundedness=groundedness_result.groundedness,
        human_review_recommended=recommended,
        review_tag=REVIEW_TAG if recommended else None,
        review_reasons=review_reasons,
    )


def make_demo_explanation(
    citations: list[dict[str, Any]],
) -> RiskExplanation:
    """Build a Task 1 explanation with the supplied citation mappings."""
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
        "citations": citations,
    }

    return build_risk_explanation(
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


def make_nli_result(
    *,
    premise: str,
    hypothesis: str,
    entailment: float,
    contradiction: float,
    neutral: float,
) -> dict[str, Any]:
    """Create a controlled score fixture for exercising routing rules."""
    scores = {
        "ENTAILMENT": entailment,
        "CONTRADICTION": contradiction,
        "NEUTRAL": neutral,
    }

    return {
        "premise": premise,
        "hypothesis": hypothesis,
        "label": max(scores, key=scores.get),
        "entailment_score": entailment,
        "contradiction_score": contradiction,
        "neutral_score": neutral,
    }


def resolved_citation() -> dict[str, Any]:
    return {
        "raw_tag": "[Clause 4]",
        "citation_type": "clause",
        "reference": "4",
        "candidate_chunk_ids": ["chunk_demo_001"],
        "match_method": "structural_identifier",
        "status": "resolved",
    }


def unresolved_citation() -> dict[str, Any]:
    return {
        "raw_tag": "[Clause 99]",
        "citation_type": "clause",
        "reference": "99",
        "candidate_chunk_ids": [],
        "match_method": None,
        "status": "unresolved",
    }


def run_task3_demo() -> None:
    """Exercise attorney-review routing using controlled score examples."""
    clause = (
        "Either party may terminate this Agreement upon "
        "thirty (30) days' written notice."
    )
    second_evidence = (
        "A separate provision states that neither party may terminate "
        "before the initial term expires."
    )
    claim = (
        "Either party may terminate the agreement after written notice."
    )

    supported = [
        make_nli_result(
            premise=clause,
            hypothesis=claim,
            entailment=0.91,
            contradiction=0.03,
            neutral=0.06,
        )
    ]
    partially_supported = [
        make_nli_result(
            premise=clause,
            hypothesis=claim,
            entailment=0.91,
            contradiction=0.03,
            neutral=0.06,
        ),
        make_nli_result(
            premise=second_evidence,
            hypothesis=claim,
            entailment=0.02,
            contradiction=0.91,
            neutral=0.07,
        ),
    ]
    unsupported = [
        make_nli_result(
            premise=clause,
            hypothesis=claim,
            entailment=0.03,
            contradiction=0.91,
            neutral=0.06,
        )
    ]

    cases = [
        (
            "Supported with all citations mapped",
            supported,
            [resolved_citation()],
            Groundedness.SUPPORTED,
            "all_resolved",
            False,
        ),
        (
            "Partially supported with all citations mapped",
            partially_supported,
            [resolved_citation()],
            Groundedness.PARTIALLY_SUPPORTED,
            "all_resolved",
            True,
        ),
        (
            "Unsupported with all citations mapped",
            unsupported,
            [resolved_citation()],
            Groundedness.UNSUPPORTED,
            "all_resolved",
            True,
        ),
        (
            "No evidence and no citation",
            [],
            [],
            Groundedness.UNVERIFIABLE,
            "no_citation",
            True,
        ),
        (
            "Supported with no citation",
            supported,
            [],
            Groundedness.SUPPORTED,
            "no_citation",
            True,
        ),
        (
            "Supported with partly mapped citations",
            supported,
            [resolved_citation(), unresolved_citation()],
            Groundedness.SUPPORTED,
            "partially_resolved",
            True,
        ),
        (
            "Supported with unresolved citations",
            supported,
            [unresolved_citation()],
            Groundedness.SUPPORTED,
            "unresolved",
            True,
        ),
    ]

    assessments: list[tuple[str, AttorneyReviewAssessment]] = []

    for (
        label,
        nli_results,
        citations,
        expected_groundedness,
        expected_citation_status,
        expected_recommendation,
    ) in cases:
        explanation = make_demo_explanation(citations)

        if explanation.citation_status != expected_citation_status:
            raise AssertionError(
                f"{label}: unexpected citation status "
                f"{explanation.citation_status}."
            )

        assessment = assess_attorney_review(explanation, nli_results)

        if assessment.groundedness != expected_groundedness:
            raise AssertionError(
                f"{label}: unexpected groundedness "
                f"{assessment.groundedness.value}."
            )

        if assessment.human_review_recommended != expected_recommendation:
            raise AssertionError(
                f"{label}: unexpected review recommendation."
            )

        if expected_recommendation and assessment.review_tag != REVIEW_TAG:
            raise AssertionError(f"{label}: review tag is missing.")

        if not expected_recommendation and assessment.review_tag is not None:
            raise AssertionError(f"{label}: unexpected review tag.")

        assessments.append((label, assessment))

    no_tag_case = assessments[0][1]
    tagged_case = assessments[1][1]

    if no_tag_case.review_reasons:
        raise AssertionError(
            "The supported, fully mapped case should have no review reason."
        )

    if not tagged_case.review_reasons:
        raise AssertionError("A recommended review must include a reason.")

    if tagged_case.verbatim_text != no_tag_case.verbatim_text:
        raise AssertionError("The Task 1 quote was not preserved.")

    if tagged_case.confidence_score != 0.91:
        raise AssertionError("The Task 2 score was not preserved.")

    print("HUMAN REVIEW RECOMMENDATION")
    print("---------------------------------------------")
    print("Supported claim with all citations mapped: no tag — PASS")
    print("Partial, unsupported, or unverifiable claim: tag — PASS")
    print("Missing, partly mapped, or unresolved citations: tag — PASS")
    print("Review recommendation includes its reason: PASS")
    print("Task 1 quote and Task 2 score preserved: PASS")
    print("Scenario results use controlled NLI score examples.")
    print("Example tagged assessment:")
    print(tagged_case.model_dump_json(indent=2))
    print("PHASE 12 TASK 3: PASS")


if __name__ == "__main__":
    run_task3_demo()