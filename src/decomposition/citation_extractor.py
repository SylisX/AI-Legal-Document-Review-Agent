"""Inline citation tag extraction for EGLR Phase 10 Task 2."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class CitationTag:
    """One inline citation tag extracted from generated legal text."""

    raw_tag: str
    citation_type: str
    reference: str

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return asdict(self)


class CitationExtractor:
    """Extract structured inline citation tags using deterministic patterns."""

    _CITATION_PATTERN = re.compile(
        r"""
        (?P<tag>
            \[
            \s*
            (?P<type>
                clause
                |section
                |page
                |paragraph
            )
            \s+
            (?P<reference>
                \d+
                (?:\.\d+)*
                (?:\s*-\s*\d+(?:\.\d+)*)?
            )
            \s*
            \]
        )
        """,
        re.IGNORECASE | re.VERBOSE,
    )

    _TYPE_NORMALIZATION = {
        "clause": "clause",
        "section": "section",
        "page": "page",
        "paragraph": "paragraph",
    }

    def extract(self, text: str) -> list[CitationTag]:
        """
        Extract inline citation tags from legal review text.

        Citation order is preserved according to the position of each
        citation in the source text.
        """
        if not text or not text.strip():
            return []

        citations: list[CitationTag] = []

        for match in self._CITATION_PATTERN.finditer(text):
            citation_type = self._TYPE_NORMALIZATION[
                match.group("type").lower()
            ]

            reference = re.sub(
                r"\s*-\s*",
                "-",
                match.group("reference").strip(),
            )

            citations.append(
                CitationTag(
                    raw_tag=match.group("tag"),
                    citation_type=citation_type,
                    reference=reference,
                )
            )

        return citations

    def extract_as_dicts(
        self,
        text: str,
    ) -> list[dict[str, Any]]:
        """Return extracted citation tags as JSON-serializable dictionaries."""
        return [
            citation.as_dict()
            for citation in self.extract(text)
        ]


def extract_citation_tags(
    text: str,
) -> list[dict[str, Any]]:
    """Convenience function returning structured citation tags."""
    return CitationExtractor().extract_as_dicts(text)