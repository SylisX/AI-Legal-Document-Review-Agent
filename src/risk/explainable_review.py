"""Phase 12 Task 1: explainable risk objects linked to project claim data."""

from __future__ import annotations

import json
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from src.decomposition.claim_citation_table import ClaimCitationTableBuilder


CitationStatus = Literal[
    "no_citation",
    "all_resolved",
    "partially_resolved",
    "unresolved",
]


class RiskSeverity(str, Enum):
    """Severity values available to risk explanations."""

    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"
    UNCLASSIFIED = "Unclassified"


class RiskExplanation(BaseModel):
    """Risk explanation with its evidence and optional claim-citation link."""

    model_config = ConfigDict(extra="forbid")

    risk_category: str = Field(min_length=1)
    severity: RiskSeverity
    explanation: str = Field(min_length=1)
    source_clause_text: str = Field(min_length=1)
    verbatim_text: str = Field(min_length=1)

    # These fields link the explanation to the existing Phase 10 claim record.
    # Character-span provenance is handled by a later Phase 12 task.
    claim_id: str | None = Field(default=None, min_length=1)
    claim_text: str | None = Field(default=None, min_length=1)
    citation_status: CitationStatus | None = None
    citation_mappings: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_quote_and_claim_link(self) -> "RiskExplanation":
        if self.verbatim_text not in self.source_clause_text:
            raise ValueError(
                "verbatim_text must appear exactly in source_clause_text."
            )

        linked_fields = (
            self.claim_id,
            self.claim_text,
            self.citation_status,
        )
        if any(value is not None for value in linked_fields):
            if not all(value is not None for value in linked_fields):
                raise ValueError(
                    "claim_id, claim_text, and citation_status must be "
                    "provided together."
                )

        return self


def build_risk_explanation(
    *,
    risk_category: str,
    severity: RiskSeverity,
    explanation: str,
    source_clause_text: str,
    verbatim_text: str,
    claim_citation_row: dict[str, Any] | None = None,
) -> RiskExplanation:
    """Build an explanation, optionally linked to a Phase 10 claim record.

    Citation status reports whether citation tags were mapped to candidate
    chunks. It does not establish that those chunks support the claim.
    """
    fields: dict[str, Any] = {
        "risk_category": risk_category,
        "severity": severity,
        "explanation": explanation,
        "source_clause_text": source_clause_text,
        "verbatim_text": verbatim_text,
    }

    if claim_citation_row is not None:
        if not isinstance(claim_citation_row, dict):
            raise TypeError("claim_citation_row must be a dictionary.")

        for key in ("claim_id", "claim_text", "citations"):
            if key not in claim_citation_row:
                raise ValueError(
                    f"Claim-citation row is missing {key!r}."
                )

        if not isinstance(claim_citation_row["claim_id"], str) or not (
            claim_citation_row["claim_id"].strip()
        ):
            raise ValueError("claim_id must be a non-empty string.")

        if not isinstance(claim_citation_row["claim_text"], str) or not (
            claim_citation_row["claim_text"].strip()
        ):
            raise ValueError("claim_text must be a non-empty string.")

        normalized_row = ClaimCitationTableBuilder().build(
            [claim_citation_row]
        )[0]

        fields.update(
            claim_id=normalized_row["claim_id"],
            claim_text=normalized_row["claim_text"],
            citation_status=normalized_row["citation_status"],
            citation_mappings=normalized_row["citations"],
        )

    return RiskExplanation(**fields)


def run_task1_demo() -> dict[str, Any]:
    """Show a risk explanation linked to a project-shaped claim record."""
    clause = (
        "Either party may terminate this Agreement upon "
        "thirty (30) days' written notice."
    )
    claim_text = (
        "Either party may terminate the agreement after written notice."
    )

    claim_citation_row = {
        "claim_id": "claim_demo_001",
        "claim_text": claim_text,
        "source_text": claim_text,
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

    explanation = build_risk_explanation(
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

    serialized = explanation.model_dump_json(indent=2)
    decoded = json.loads(serialized)

    if decoded["claim_id"] != claim_citation_row["claim_id"]:
        raise AssertionError("Claim ID was not preserved.")
    if decoded["claim_text"] != claim_text:
        raise AssertionError("Claim text was not preserved.")
    if decoded["citation_status"] != "all_resolved":
        raise AssertionError("Citation mapping status was not derived.")
    if decoded["verbatim_text"] not in decoded["source_clause_text"]:
        raise AssertionError("The quote is not contained in the supplied clause.")
    if decoded["severity"] != RiskSeverity.UNCLASSIFIED.value:
        raise AssertionError("Unassessed severity was represented incorrectly.")

    try:
        build_risk_explanation(
            risk_category="Termination For Convenience",
            severity=RiskSeverity.UNCLASSIFIED,
            explanation="Invalid quote example.",
            source_clause_text=clause,
            verbatim_text="This text is absent from the clause.",
            claim_citation_row=claim_citation_row,
        )
    except ValidationError:
        invalid_quote_rejected = True
    else:
        raise AssertionError("A quote absent from the clause was accepted.")

    print("RISK EXPLANATION")
    print("-----------------------------------------")
    print("Risk explanation linked to claim record: PASS")
    print("Citation mapping status attached: PASS")
    print("Unassessed severity represented explicitly: PASS")
    print("Verbatim quote linked to supplied clause text: PASS")
    print(f"Invalid quote rejected: {'PASS' if invalid_quote_rejected else 'FAIL'}")
    print("Machine-readable object:")
    print(serialized)
    print("PHASE 12 TASK 1: PASS")

    return decoded


if __name__ == "__main__":
    run_task1_demo()