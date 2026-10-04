"""Map extracted citation tags to candidate evidence chunk IDs.

EGLR Phase 10 Task 3.

This module performs deterministic candidate mapping only.
It does NOT verify whether a citation actually supports a claim.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CitationCandidateMapping:
    """Candidate evidence mapping for one inline citation."""

    raw_tag: str
    citation_type: str
    reference: str
    candidate_chunk_ids: list[str]
    match_method: str | None
    status: str

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return asdict(self)


class CitationCandidateMapper:
    """Map citation tags to candidate chunk IDs using Phase 2 metadata."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks

    @classmethod
    def from_chunks_file(
        cls,
        chunks_path: str | Path,
    ) -> "CitationCandidateMapper":
        """Load Phase 2 chunks from chunks_with_ids.json."""
        path = Path(chunks_path)

        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)

        chunks = data.get("chunks")

        if not isinstance(chunks, list):
            raise ValueError(
                "Expected 'chunks' to be a list in chunks_with_ids.json."
            )

        return cls(chunks)

    @staticmethod
    def _normalize_reference(reference: str) -> str:
        """Normalize a citation reference for deterministic matching."""
        return reference.strip().replace(" ", "")

    @staticmethod
    def _identifier_matches(
        identifier: str | None,
        reference: str,
    ) -> bool:
        """Return True when a structural identifier exactly matches."""
        if identifier is None:
            return False

        return str(identifier).strip() == reference

    @staticmethod
    def _extract_numeric_page(reference: str) -> int | None:
        """Convert a page reference into an integer when possible."""
        if not re.fullmatch(r"\d+", reference):
            return None

        return int(reference)

    def _map_structural_identifier(
        self,
        reference: str,
    ) -> list[str]:
        """Find chunks whose structural context contains the identifier."""
        candidate_ids: list[str] = []

        for chunk in self.chunks:
            chunk_id = chunk.get("chunk_id")

            if not chunk_id:
                continue

            structural_context = chunk.get("structural_context", [])

            for item in structural_context:
                if not isinstance(item, dict):
                    continue

                identifier = item.get("identifier")

                if self._identifier_matches(identifier, reference):
                    candidate_ids.append(str(chunk_id))
                    break

        return candidate_ids

    def _map_page(
        self,
        reference: str,
    ) -> list[str]:
        """Find chunks whose page coverage contains the cited page."""
        page_number = self._extract_numeric_page(reference)

        if page_number is None:
            return []

        candidate_ids: list[str] = []

        for chunk in self.chunks:
            chunk_id = chunk.get("chunk_id")

            if not chunk_id:
                continue

            pages = chunk.get("pages", [])

            if page_number in pages:
                candidate_ids.append(str(chunk_id))

        return candidate_ids

    def map_citation(
        self,
        citation: dict[str, Any],
    ) -> CitationCandidateMapping:
        """Map one extracted citation to candidate evidence chunks."""
        raw_tag = str(citation.get("raw_tag", ""))
        citation_type = str(citation.get("citation_type", "")).lower()
        reference = self._normalize_reference(
            str(citation.get("reference", ""))
        )

        candidate_chunk_ids: list[str] = []
        match_method: str | None = None

        if citation_type in {"clause", "section"}:
            candidate_chunk_ids = self._map_structural_identifier(
                reference
            )

            if candidate_chunk_ids:
                match_method = "structural_identifier"

        elif citation_type == "page":
            candidate_chunk_ids = self._map_page(reference)

            if candidate_chunk_ids:
                match_method = "page_coverage"

        elif citation_type == "paragraph":
            # Phase 2 currently does not provide a reliable paragraph
            # identifier, so paragraph citations must not be guessed.
            candidate_chunk_ids = []
            match_method = None

        status = (
            "resolved"
            if candidate_chunk_ids
            else "unresolved"
        )

        return CitationCandidateMapping(
            raw_tag=raw_tag,
            citation_type=citation_type,
            reference=reference,
            candidate_chunk_ids=candidate_chunk_ids,
            match_method=match_method,
            status=status,
        )

    def map_citations(
        self,
        citations: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Map all extracted citations while preserving citation order."""
        return [
            self.map_citation(citation).as_dict()
            for citation in citations
        ]


def map_citation_tags(
    citations: list[dict[str, Any]],
    chunks_path: str | Path,
) -> list[dict[str, Any]]:
    """Convenience function for citation-to-chunk candidate mapping."""
    mapper = CitationCandidateMapper.from_chunks_file(chunks_path)
    return mapper.map_citations(citations)