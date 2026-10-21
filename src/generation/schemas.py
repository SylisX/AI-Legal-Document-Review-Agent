"""Structured output schemas for evidence-grounded legal review."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


RiskType = Literal[
    "Termination",
    "Payment",
    "Liability",
    "Indemnity",
    "Confidentiality",
    "Data protection",
    "Intellectual property",
    "Assignment",
    "Renewal",
    "Representations and warranties",
    "Insurance",
    "Dispute resolution",
    "Governing law",
    "Other",
]


class AtomicClaim(BaseModel):
    """A single document-grounded claim in the legal review."""

    model_config = ConfigDict(extra="forbid")

    claim: str = Field(min_length=1)
    cited_evidence_ids: list[str] = Field(min_length=1)


class ContractRiskFinding(BaseModel):
    """A party-specific, evidence-linked heuristic review finding."""

    model_config = ConfigDict(extra="forbid")

    risk_type: RiskType
    title: str | None = Field(default=None, min_length=1, max_length=200)
    risk_score: int = Field(ge=0, le=100)
    explanation: str = Field(min_length=1)
    cited_evidence_ids: list[str] = Field(min_length=1, max_length=5)


class LegalReview(BaseModel):
    """Structured EGLR-HV legal-document review."""

    model_config = ConfigDict(extra="forbid")

    review_summary: str = Field(min_length=1)
    atomic_claims: list[AtomicClaim]
    cited_evidence_ids: list[str]
    # Default preserves compatibility with existing benchmark records that
    # were created before risk findings were added.
    risk_findings: list[ContractRiskFinding] = Field(default_factory=list)
