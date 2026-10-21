"""Focused-source selection regressions for provision-level NLI checks."""

from __future__ import annotations

from src.pipeline.master_controller import focused_cited_context


def main() -> None:
    source = (
        "(v) Umbrella/Excess Liability insurance with limits of at least "
        "$10,000,000 each occurrence, claim or wrongful act. "
        "(vi) Professional Liability (Errors & Omissions) insurance with "
        "limits of at least $5,000,000 each claim or wrongful act. "
        "(vii) Explosion, Collapse, and Underground Damage Liability."
    )
    split = source.index("(vi)")
    cited = source[split:]
    chunks = [
        {
            "chunk_id": "source",
            "char_start": 0,
            "char_end": len(source),
            "text": source,
        },
        {
            "chunk_id": "citation",
            "char_start": split,
            "char_end": len(source),
            "text": cited,
        },
    ]

    professional = focused_cited_context(
        chunks,
        "citation",
        cited,
        "Professional Liability insurance has limits of at least "
        "$5,000,000 per claim or wrongful act.",
    )
    assert "Professional Liability" in professional
    assert "$5,000,000" in professional
    assert "$10,000,000" not in professional
    assert "Umbrella/Excess" not in professional

    umbrella_prefix = "(v) Umbrella/Excess Liability insurance "
    umbrella_clause = (
        "with limits of at least $10,000,000 each occurrence, claim or "
        "wrongful act with terms at least as broad as underlying policies."
    )
    umbrella_start = len(umbrella_prefix)
    adjacent_chunks = [
        {
            "chunk_id": "umbrella-heading",
            "char_start": 0,
            "char_end": umbrella_start,
            "text": umbrella_prefix,
        },
        {
            "chunk_id": "umbrella-citation",
            "char_start": umbrella_start,
            "char_end": umbrella_start + len(umbrella_clause),
            "text": umbrella_clause,
        },
    ]
    focused_umbrella = focused_cited_context(
        adjacent_chunks,
        "umbrella-citation",
        umbrella_clause,
        "Umbrella/Excess Liability insurance has limits of at least "
        "$10,000,000 per occurrence, claim, or wrongful act.",
    )
    assert focused_umbrella.startswith(umbrella_prefix)
    assert "$10,000,000" in focused_umbrella

    # PDF extractors commonly insert line breaks at visual wraps, even
    # inside a numbered clause. Focused selection must retain the complete
    # umbrella limit sentence rather than treating each extracted line as a
    # separate semantic unit.
    wrapped_umbrella = (
        "(v) Umbrella/Excess Liability insurance with limits of at least\n"
        "$10,000,000 each occurrence, claim or\n"
        "wrongful act with terms and conditions at least as broad as the\n"
        "underlying Commercial General Liability, Business Automobile\n"
        "Liability, and Employers Liability policies.\n"
        "(vi) Professional Liability (Errors & Omissions) insurance with\n"
        "limits of at least $5,000,000 each claim or wrongful act."
    )
    citation_start = wrapped_umbrella.index("$10,000,000")
    wrapped_focused = focused_cited_context(
        [
            {
                "chunk_id": "wrapped-prefix",
                "char_start": 0,
                "char_end": citation_start,
                "text": wrapped_umbrella[:citation_start],
            },
            {
                "chunk_id": "wrapped-citation",
                "char_start": citation_start,
                "char_end": len(wrapped_umbrella),
                "text": wrapped_umbrella[citation_start:],
            },
        ],
        "wrapped-citation",
        wrapped_umbrella[citation_start:],
        "Umbrella/Excess Liability insurance must have limits of at least "
        "$10,000,000 per occurrence, claim, or wrongful act.",
    )
    assert "Umbrella/Excess Liability" in wrapped_focused
    assert "$10,000,000 each occurrence, claim or" in wrapped_focused
    assert "wrongful act" in wrapped_focused
    assert "Professional Liability" not in wrapped_focused

    renewal_prefix = "Renewal of this Agreement "
    renewal_clause = "requires 30 days' written notice before expiration."
    renewal_start = len(renewal_prefix)
    renewal_chunks = [
        {
            "chunk_id": "renewal-heading",
            "char_start": 0,
            "char_end": renewal_start,
            "text": renewal_prefix,
        },
        {
            "chunk_id": "renewal-citation",
            "char_start": renewal_start,
            "char_end": renewal_start + len(renewal_clause),
            "text": renewal_clause,
        },
    ]
    focused_renewal = focused_cited_context(
        renewal_chunks,
        "renewal-citation",
        renewal_clause,
        "Renewal of this Agreement requires 30 days written notice before "
        "expiration.",
    )
    assert focused_renewal.startswith(renewal_prefix)
    assert "30 days' written notice" in focused_renewal

    umbrella = focused_cited_context(
        chunks,
        "citation",
        cited,
        "Umbrella/Excess Liability insurance has limits of at least "
        "$10,000,000 per occurrence, claim, or wrongful act.",
    )
    assert "Umbrella/Excess Liability" in umbrella
    assert "$10,000,000" in umbrella
    assert "$5,000,000" not in umbrella

    print("Professional Liability source isolation: PASS")
    print("Umbrella Liability source isolation: PASS")
    print("Adjacent-chunk Umbrella heading retention: PASS")
    print("PDF-wrapped Umbrella sentence retention: PASS")
    print("Adjacent-chunk Renewal heading retention: PASS")


if __name__ == "__main__":
    main()
