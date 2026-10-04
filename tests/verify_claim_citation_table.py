"""Verification for EGLR Phase 10 Task 4."""

from __future__ import annotations

import json

from src.decomposition.claim_citation_table import (
    ClaimCitationTableBuilder,
)


def main() -> None:
    print("=" * 70)
    print("PHASE 10 TASK 4 — MACHINE-READABLE CLAIM-CITATION TABLE")
    print("=" * 70)

    builder = ClaimCitationTableBuilder()

    claims = [
        {
            "claim_id": "claim_001",
            "claim_text": (
                "The agreement contains a structural reference to "
                "section 2.1."
            ),
            "source_text": (
                "The agreement contains a structural reference to "
                "section 2.1 [Clause 2.1]."
            ),
            "citations": [
                {
                    "raw_tag": "[Clause 2.1]",
                    "citation_type": "clause",
                    "reference": "2.1",
                    "candidate_chunk_ids": [
                        "dda58fa4-6ed4-5202-a2ae-3e5479c79c2e",
                        "495649ac-dd73-57ea-87b5-78b1f8984ee3",
                    ],
                    "match_method": "structural_identifier",
                    "status": "resolved",
                }
            ],
        },
        {
            "claim_id": "claim_002",
            "claim_text": (
                "The cited page is associated with candidate evidence chunks."
            ),
            "source_text": (
                "The cited page is associated with candidate evidence "
                "chunks [Page 16]."
            ),
            "citations": [
                {
                    "raw_tag": "[Page 16]",
                    "citation_type": "page",
                    "reference": "16",
                    "candidate_chunk_ids": [
                        "a94146ce-7434-5d0c-9166-3e1122c9c138",
                        "57c81fa3-531e-596b-83eb-5ea80303dabe",
                    ],
                    "match_method": "page_coverage",
                    "status": "resolved",
                }
            ],
        },
        {
            "claim_id": "claim_003",
            "claim_text": "The citation could not be resolved.",
            "source_text": (
                "The citation could not be resolved [Clause 99.99]."
            ),
            "citations": [
                {
                    "raw_tag": "[Clause 99.99]",
                    "citation_type": "clause",
                    "reference": "99.99",
                    "candidate_chunk_ids": [],
                    "match_method": None,
                    "status": "unresolved",
                }
            ],
        },
        {
            "claim_id": "claim_004",
            "claim_text": "This claim has no citation.",
            "source_text": "This claim has no citation.",
            "citations": [],
        },
    ]

    table = builder.build(claims)

    print("\nGenerated Claim-Citation Table:")
    print(json.dumps(table, indent=2, ensure_ascii=False))

    assert len(table) == 4
    print("\n1. Table row count: PASS")

    first = table[0]

    assert first["claim_id"] == "claim_001"
    assert first["claim_text"]
    assert first["source_text"]
    assert len(first["citations"]) == 1

    print("2. Claim/source/citation fields: PASS")

    assert (
        first["citations"][0]["raw_tag"]
        == "[Clause 2.1]"
    )

    assert (
        first["citations"][0]["match_method"]
        == "structural_identifier"
    )

    assert (
        first["citations"][0]["status"]
        == "resolved"
    )

    assert len(
        first["citations"][0]["candidate_chunk_ids"]
    ) >= 1

    print("3. Resolved citation mapping preserved: PASS")

    unresolved = table[2]

    assert unresolved["citation_status"] == "unresolved"
    assert unresolved["citations"][0]["candidate_chunk_ids"] == []
    assert unresolved["citations"][0]["match_method"] is None

    print("4. Unresolved citation state preserved: PASS")

    no_citation = table[3]

    assert no_citation["citation_status"] == "no_citation"
    assert no_citation["citations"] == []

    print("5. No-citation claim handling: PASS")

    assert (
        table[0]["citation_status"]
        == "all_resolved"
    )

    assert (
        table[2]["citation_status"]
        == "unresolved"
    )

    assert (
        table[3]["citation_status"]
        == "no_citation"
    )

    print("6. Citation status classification: PASS")

    serialized = json.dumps(
        table,
        ensure_ascii=False,
    )

    restored = json.loads(serialized)

    assert restored == table

    print("7. JSON serialization round-trip: PASS")

    print("\n" + "=" * 70)
    print("FINAL RESULT: PHASE 10 TASK 4 — PASS")
    print("=" * 70)


if __name__ == "__main__":
    main()