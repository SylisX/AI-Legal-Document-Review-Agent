"""Structured output schemas for EGLR Phase 9 Task 3.

Task 3 scope:
- Define the machine-readable legal review structure.
- Enforce required review fields with Pydantic.
- Validate atomic claims and their supporting evidence IDs.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class AtomicClaim(BaseModel):
    """A single document-grounded claim in the legal review."""

    model_config = ConfigDict(extra="forbid")

    claim: str = Field(
        ...,
        min_length=1,
        description="A substantive claim supported by supplied evidence.",
    )

    cited_evidence_ids: list[str] = Field(
        ...,
        min_length=1,
        description="Evidence IDs that directly support the claim.",
    )


class LegalReview(BaseModel):
    """Structured EGLR legal-document review."""

    model_config = ConfigDict(extra="forbid")

    review_summary: str = Field(
        ...,
        min_length=1,
        description="Concise evidence-grounded summary of the review.",
    )

    atomic_claims: list[AtomicClaim] = Field(
        ...,
        description="Individual evidence-grounded claims.",
    )

    cited_evidence_ids: list[str] = Field(
        ...,
        description="All evidence IDs cited across the review.",
    )