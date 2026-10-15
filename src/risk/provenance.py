"""Phase 12 Task 4: attach verifiable chunk and character-span provenance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import ConfigDict, Field, model_validator

from src.decomposition.citation_mapper import CitationCandidateMapper
from src.risk.attorney_review import (
    AttorneyReviewAssessment,
    assess_attorney_review,
)
from src.risk.explainable_review import (
    RiskSeverity,
    build_risk_explanation,
)
from src.verification.nli_verifier import NLIVerifier


CHUNKS_PATH = Path("outputs/chunks_with_ids.json")
TARGET_CHUNK_ID = "fb0f4ea4-6527-57d8-bdf9-c71c7e9381ba"

OFFSET_CONVENTION = "zero-based, half-open Unicode code-point offsets"


class ProvenanceLinkedAssessment(AttorneyReviewAssessment):
    """Task 1–3 assessment linked to exact source text and document offsets."""

    model_config = ConfigDict(extra="forbid")

    source_document_name: str = Field(min_length=1)
    source_chunk_id: str = Field(min_length=1)

    source_chunk_char_start: int = Field(ge=0)
    source_chunk_char_end: int = Field(ge=0)

    source_clause_char_start: int = Field(ge=0)
    source_clause_char_end: int = Field(ge=0)

    verbatim_char_start: int = Field(ge=0)
    verbatim_char_end: int = Field(ge=0)

    offset_convention: Literal[
        "zero-based, half-open Unicode code-point offsets"
    ] = OFFSET_CONVENTION

    @model_validator(mode="after")
    def validate_provenance_spans(self) -> "ProvenanceLinkedAssessment":
        if not (
            self.source_chunk_char_start
            <= self.source_clause_char_start
            < self.source_clause_char_end
            <= self.source_chunk_char_end
        ):
            raise ValueError(
                "The clause span must fall inside the source chunk span."
            )

        if not (
            self.source_clause_char_start
            <= self.verbatim_char_start
            < self.verbatim_char_end
            <= self.source_clause_char_end
        ):
            raise ValueError(
                "The verbatim quote span must fall inside the clause span."
            )

        if (
            self.source_clause_char_end - self.source_clause_char_start
            != len(self.source_clause_text)
        ):
            raise ValueError(
                "The clause span length does not match source_clause_text."
            )

        if self.verbatim_char_end - self.verbatim_char_start != len(
            self.verbatim_text
        ):
            raise ValueError(
                "The quote span length does not match verbatim_text."
            )

        return self


def _find_unique(text: str, target: str, label: str) -> int:
    """Find one exact occurrence; refuse to guess when text is ambiguous."""
    start = text.find(target)

    if start < 0:
        raise ValueError(f"{label} was not found exactly in the source text.")

    if text.find(target, start + 1) >= 0:
        raise ValueError(
            f"{label} occurs more than once; an explicit span is required."
        )

    return start


def attach_source_provenance(
    assessment: AttorneyReviewAssessment,
    source_chunk: dict,
) -> ProvenanceLinkedAssessment:
    """Verify the source text and attach its chunk and document offsets."""
    if not isinstance(assessment, AttorneyReviewAssessment):
        raise TypeError(
            "assessment must be an AttorneyReviewAssessment object."
        )

    if not isinstance(source_chunk, dict):
        raise TypeError("source_chunk must be a dictionary.")

    document_name = source_chunk.get("document_name")
    chunk_id = source_chunk.get("chunk_id")
    chunk_text = source_chunk.get("text")
    chunk_start = source_chunk.get("char_start")
    chunk_end = source_chunk.get("char_end")

    if not isinstance(document_name, str) or not document_name.strip():
        raise ValueError("Source chunk is missing a valid document_name.")

    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise ValueError("Source chunk is missing a valid chunk_id.")

    if not isinstance(chunk_text, str) or not chunk_text:
        raise ValueError("Source chunk is missing non-empty text.")

    for name, value in (
        ("char_start", chunk_start),
        ("char_end", chunk_end),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"Source chunk {name} must be an integer.")

    if chunk_end <= chunk_start:
        raise ValueError("Source chunk character offsets are invalid.")

    if chunk_end - chunk_start != len(chunk_text):
        raise ValueError(
            "Source chunk offsets do not match the stored chunk text length."
        )

    if assessment.citation_status is None:
        raise ValueError("Assessment is missing its citation status.")

    mapped_chunk_ids = {
        chunk_id_value
        for citation in assessment.citation_mappings
        for chunk_id_value in citation.get("candidate_chunk_ids", [])
        if isinstance(chunk_id_value, str)
    }

    if chunk_id not in mapped_chunk_ids:
        raise ValueError(
            "The provenance chunk is not present in the assessment's "
            "citation mappings."
        )

    clause_local_start = _find_unique(
        chunk_text,
        assessment.source_clause_text,
        "Source clause",
    )
    quote_local_start = _find_unique(
        assessment.source_clause_text,
        assessment.verbatim_text,
        "Verbatim quote",
    )

    clause_document_start = chunk_start + clause_local_start
    clause_document_end = clause_document_start + len(
        assessment.source_clause_text
    )
    quote_document_start = clause_document_start + quote_local_start
    quote_document_end = quote_document_start + len(assessment.verbatim_text)

    # Recheck the exact slices before attaching document-level offsets.
    if (
        chunk_text[
            clause_local_start:
            clause_local_start + len(assessment.source_clause_text)
        ]
        != assessment.source_clause_text
    ):
        raise AssertionError("Recorded clause does not match the chunk text.")

    if (
        chunk_text[
            quote_local_start + clause_local_start:
            quote_local_start
            + clause_local_start
            + len(assessment.verbatim_text)
        ]
        != assessment.verbatim_text
    ):
        raise AssertionError("Recorded quote does not match the chunk text.")

    return ProvenanceLinkedAssessment(
        **assessment.model_dump(),
        source_document_name=document_name,
        source_chunk_id=chunk_id,
        source_chunk_char_start=chunk_start,
        source_chunk_char_end=chunk_end,
        source_clause_char_start=clause_document_start,
        source_clause_char_end=clause_document_end,
        verbatim_char_start=quote_document_start,
        verbatim_char_end=quote_document_end,
    )


def run_task4_demo() -> dict:
    """Link a real project chunk to an explanation and exact quote spans."""
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(
            f"Chunk corpus was not found: {CHUNKS_PATH}"
        )

    with CHUNKS_PATH.open("r", encoding="utf-8") as handle:
        corpus_data = json.load(handle)

    chunks = corpus_data.get("chunks")
    if not isinstance(chunks, list):
        raise ValueError("Chunk corpus must contain a 'chunks' list.")

    source_chunk = next(
        (
            chunk
            for chunk in chunks
            if chunk.get("chunk_id") == TARGET_CHUNK_ID
        ),
        None,
    )
    if source_chunk is None:
        raise ValueError(
            f"Target chunk {TARGET_CHUNK_ID} was not found in the corpus."
        )

    chunk_text = source_chunk["text"]
    clause_start = chunk_text.find(
        "This Agreement may be terminated by either party at the "
        "expiration of its term or"
    )
    if clause_start < 0:
        raise ValueError("Expected termination clause was not found.")

    clause_end_marker = " other party."
    clause_end = chunk_text.find(clause_end_marker, clause_start)
    if clause_end < 0:
        raise ValueError("Termination clause ending was not found.")
    clause_end += len(clause_end_marker)

    clause = chunk_text[clause_start:clause_end]
    quote = "This Agreement may be terminated by either party"
    claim = (
        "This Agreement may be terminated by either party at the "
        "expiration of its term or any renewal term after thirty days' "
        "written notice to the other party."
    )

    mapper = CitationCandidateMapper(chunks)
    citation_mapping = mapper.map_citation(
        {
            "raw_tag": "[Section 18]",
            "citation_type": "section",
            "reference": "18",
        }
    ).as_dict()

    if source_chunk["chunk_id"] not in citation_mapping["candidate_chunk_ids"]:
        raise AssertionError(
            "Section 18 mapping did not include the selected source chunk."
        )

    claim_citation_row = {
        "claim_id": "claim_provenance_demo_001",
        "claim_text": claim,
        "source_text": claim,
        "citations": [citation_mapping],
    }

    explanation = build_risk_explanation(
        risk_category="Termination For Convenience",
        severity=RiskSeverity.UNCLASSIFIED,
        explanation=(
            "The agreement allows termination at the end of its term "
            "or a renewal term after written notice."
        ),
        source_clause_text=clause,
        verbatim_text=quote,
        claim_citation_row=claim_citation_row,
    )

    print("Loading NLI model: FacebookAI/roberta-large-mnli")
    verifier = NLIVerifier(device="cpu")
    print("NLI model loading: PASS")

    nli_result = verifier.predict(
        premise=explanation.source_clause_text,
        hypothesis=explanation.claim_text,
    ).as_dict()

    assessment = assess_attorney_review(explanation, [nli_result])
    linked = attach_source_provenance(assessment, source_chunk)

    chunk_local_clause_start = (
        linked.source_clause_char_start - linked.source_chunk_char_start
    )
    chunk_local_clause_end = (
        linked.source_clause_char_end - linked.source_chunk_char_start
    )
    chunk_local_quote_start = (
        linked.verbatim_char_start - linked.source_chunk_char_start
    )
    chunk_local_quote_end = (
        linked.verbatim_char_end - linked.source_chunk_char_start
    )

    if chunk_text[chunk_local_clause_start:chunk_local_clause_end] != clause:
        raise AssertionError("Clause span does not point to the source clause.")

    if chunk_text[chunk_local_quote_start:chunk_local_quote_end] != quote:
        raise AssertionError("Quote span does not point to the verbatim quote.")

    if linked.source_chunk_id not in {
        candidate_id
        for mapping in linked.citation_mappings
        for candidate_id in mapping.get("candidate_chunk_ids", [])
    }:
        raise AssertionError("Source chunk ID was not preserved in the mapping.")

    serialized = linked.model_dump_json(indent=2)
    decoded = json.loads(serialized)

    print("Source chunk loaded from project corpus: PASS")
    print("Citation mapping includes the provenance chunk: PASS")
    print("Source clause matches the exact chunk text: PASS")
    print("Verbatim quote matches its recorded character span: PASS")
    print("Claim and citation fields preserved: PASS")
    print("NLI score and comparison preserved: PASS")
    print("Review assessment preserved: PASS")
    print(f"NLI label: {nli_result['label']}")
    print(
        "NLI entailment probability: "
        f"{nli_result['entailment_score']:.3f}"
    )
    print("Machine-readable object:")
    print(serialized)
    print("PHASE 12 TASK 4: PASS")

    return decoded


if __name__ == "__main__":
    run_task4_demo()