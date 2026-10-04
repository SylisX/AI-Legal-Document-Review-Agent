"""Verification for EGLR Phase 10 Task 3."""

from __future__ import annotations

import json
from pathlib import Path

from src.decomposition.citation_mapper import (
    CitationCandidateMapper,
)


CHUNKS_PATH = Path("outputs/chunks_with_ids.json")


def load_chunks() -> list[dict]:
    with CHUNKS_PATH.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    return data["chunks"]


def main() -> None:
    print("CITATION TO CANDIDATE CHUNK MAPPING")

    chunks = load_chunks()

    print(f"Loaded chunks: {len(chunks)}")

    assert len(chunks) == 42
    print("1. Phase 2 chunk count check: PASS")

    mapper = CitationCandidateMapper(chunks)

    # ------------------------------------------------------------
    # Test 1 — Exact structural identifier
    # ------------------------------------------------------------
    clause_citation = {
        "raw_tag": "[Clause 2.1]",
        "citation_type": "clause",
        "reference": "2.1",
    }

    clause_result = mapper.map_citation(clause_citation)

    print("\nClause mapping:")
    print(json.dumps(clause_result.as_dict(), indent=2))

    assert clause_result.citation_type == "clause"
    assert clause_result.reference == "2.1"
    assert clause_result.status == "resolved"
    assert clause_result.match_method == "structural_identifier"
    assert len(clause_result.candidate_chunk_ids) >= 1

    print("2. Clause citation → candidate chunk IDs: PASS")

    # ------------------------------------------------------------
    # Test 2 — Page mapping
    # ------------------------------------------------------------
    page_citation = {
        "raw_tag": "[Page 16]",
        "citation_type": "page",
        "reference": "16",
    }

    page_result = mapper.map_citation(page_citation)

    print("\nPage mapping:")
    print(json.dumps(page_result.as_dict(), indent=2))

    assert page_result.citation_type == "page"
    assert page_result.reference == "16"
    assert page_result.status == "resolved"
    assert page_result.match_method == "page_coverage"
    assert len(page_result.candidate_chunk_ids) >= 1

    print("3. Page citation → candidate chunk IDs: PASS")

    # ------------------------------------------------------------
    # Test 3 — Overlapping chunks can produce multiple candidates
    # ------------------------------------------------------------
    assert len(page_result.candidate_chunk_ids) >= 1

    for chunk_id in page_result.candidate_chunk_ids:
        assert isinstance(chunk_id, str)
        assert len(chunk_id) == 36

    print("4. Candidate UUID format validation: PASS")

    # ------------------------------------------------------------
    # Test 4 — Unresolved clause must not fabricate evidence
    # ------------------------------------------------------------
    unresolved_clause = {
        "raw_tag": "[Clause 99.99]",
        "citation_type": "clause",
        "reference": "99.99",
    }

    unresolved_result = mapper.map_citation(unresolved_clause)

    print("\nUnresolved citation:")
    print(json.dumps(unresolved_result.as_dict(), indent=2))

    assert unresolved_result.status == "unresolved"
    assert unresolved_result.candidate_chunk_ids == []
    assert unresolved_result.match_method is None

    print("5. Unresolved citation does not fabricate chunk IDs: PASS")

    # ------------------------------------------------------------
    # Test 5 — Paragraph citation must remain unresolved
    # ------------------------------------------------------------
    paragraph_citation = {
        "raw_tag": "[Paragraph 14]",
        "citation_type": "paragraph",
        "reference": "14",
    }

    paragraph_result = mapper.map_citation(paragraph_citation)

    print("\nParagraph citation:")
    print(json.dumps(paragraph_result.as_dict(), indent=2))

    assert paragraph_result.status == "unresolved"
    assert paragraph_result.candidate_chunk_ids == []
    assert paragraph_result.match_method is None

    print("6. Unsupported paragraph mapping remains unresolved: PASS")

    # ------------------------------------------------------------
    # Test 6 — Multiple citations preserve order
    # ------------------------------------------------------------
    citations = [
        {
            "raw_tag": "[Clause 2.1]",
            "citation_type": "clause",
            "reference": "2.1",
        },
        {
            "raw_tag": "[Page 16]",
            "citation_type": "page",
            "reference": "16",
        },
        {
            "raw_tag": "[Clause 99.99]",
            "citation_type": "clause",
            "reference": "99.99",
        },
    ]

    results = mapper.map_citations(citations)

    assert [item["raw_tag"] for item in results] == [
        "[Clause 2.1]",
        "[Page 16]",
        "[Clause 99.99]",
    ]

    print("7. Citation order preservation: PASS")

    # ------------------------------------------------------------
    # Final result
    # ------------------------------------------------------------
    print("\n" + "=" * 70)
    print("FINAL RESULT: PHASE 10 TASK 3 — PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()