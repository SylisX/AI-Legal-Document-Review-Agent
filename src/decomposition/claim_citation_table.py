"""Machine-readable claim-citation table construction for EGLR Phase 10 Task 4."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ClaimCitationRow:
    """One atomic claim linked to its extracted citation mappings."""

    claim_id: str
    claim_text: str
    source_text: str
    citations: list[dict[str, Any]]
    citation_status: str

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return asdict(self)


class ClaimCitationTableBuilder:
    """Construct a deterministic machine-readable claim-citation table."""

    @staticmethod
    def _citation_status(
        citations: list[dict[str, Any]],
    ) -> str:
        """Determine citation mapping status without judging evidence support."""

        if not citations:
            return "no_citation"

        if all(
            citation.get("status") == "resolved"
            for citation in citations
        ):
            return "all_resolved"

        if any(
            citation.get("status") == "resolved"
            for citation in citations
        ):
            return "partially_resolved"

        return "unresolved"

    def build(
        self,
        claims: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Construct the machine-readable claim-citation table.

        Expected claim structure:

        {
            "claim_id": "...",
            "claim_text": "...",
            "source_text": "...",
            "citations": [...]
        }

        Citation dictionaries are expected to contain the mappings
        produced by Phase 10 Task 3.
        """

        rows: list[dict[str, Any]] = []

        for index, claim in enumerate(claims, start=1):
            claim_id = str(
                claim.get("claim_id") or f"claim_{index:03d}"
            )

            claim_text = str(
                claim.get("claim_text", "")
            ).strip()

            source_text = str(
                claim.get("source_text", claim_text)
            ).strip()

            citations = claim.get("citations", [])

            if not isinstance(citations, list):
                raise TypeError(
                    f"Citations for {claim_id} must be a list."
                )

            normalized_citations: list[dict[str, Any]] = []

            for citation in citations:
                if not isinstance(citation, dict):
                    raise TypeError(
                        f"Each citation for {claim_id} must be a dictionary."
                    )

                normalized_citations.append(dict(citation))

            row = ClaimCitationRow(
                claim_id=claim_id,
                claim_text=claim_text,
                source_text=source_text,
                citations=normalized_citations,
                citation_status=self._citation_status(
                    normalized_citations
                ),
            )

            rows.append(row.as_dict())

        return rows


def build_claim_citation_table(
    claims: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convenience function for deterministic table construction."""
    return ClaimCitationTableBuilder().build(claims)