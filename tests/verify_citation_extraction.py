"""Verification for EGLR Phase 10 Task 2."""

from __future__ import annotations

from src.decomposition.citation_extractor import (
    CitationExtractor,
)


def assert_equal(actual, expected, message: str) -> None:
    """Assert equality with a useful verification message."""
    if actual != expected:
        raise AssertionError(
            f"{message}\nExpected: {expected}\nActual:   {actual}"
        )


def main() -> None:
    print("=" * 72)
    print("EGLR PHASE 10 TASK 2 — INLINE CITATION TAG EXTRACTION")
    print("=" * 72)

    extractor = CitationExtractor()

    # ---------------------------------------------------------------
    # 1. Basic citation extraction
    # ---------------------------------------------------------------
    print("\n[1] Basic citation extraction...")

    text = (
        "The agreement may be terminated upon thirty days' "
        "written notice [Clause 8.2]. "
        "The governing law is Massachusetts [Page 14]."
    )

    citations = extractor.extract(text)

    print("Input:")
    print(text)

    for citation in citations:
        print(f"  {citation}")

    assert_equal(
        len(citations),
        2,
        "Two citation tags should be extracted.",
    )

    assert_equal(
        citations[0].raw_tag,
        "[Clause 8.2]",
        "First raw citation tag is incorrect.",
    )

    assert_equal(
        citations[0].citation_type,
        "clause",
        "First citation type is incorrect.",
    )

    assert_equal(
        citations[0].reference,
        "8.2",
        "First citation reference is incorrect.",
    )

    assert_equal(
        citations[1].raw_tag,
        "[Page 14]",
        "Second raw citation tag is incorrect.",
    )

    assert_equal(
        citations[1].citation_type,
        "page",
        "Second citation type is incorrect.",
    )

    assert_equal(
        citations[1].reference,
        "14",
        "Second citation reference is incorrect.",
    )

    print("Basic citation extraction: PASS")

    # ---------------------------------------------------------------
    # 2. Supported citation types
    # ---------------------------------------------------------------
    print("\n[2] Supported citation types...")

    text = (
        "Clause reference [Clause 8.2]. "
        "Section reference [Section 3.1]. "
        "Page reference [Page 14]. "
        "Paragraph reference [Paragraph 12]."
    )

    citations = extractor.extract(text)

    assert_equal(
        len(citations),
        4,
        "All four supported citation types should be extracted.",
    )

    expected = [
        ("clause", "8.2"),
        ("section", "3.1"),
        ("page", "14"),
        ("paragraph", "12"),
    ]

    actual = [
        (citation.citation_type, citation.reference)
        for citation in citations
    ]

    assert_equal(
        actual,
        expected,
        "Citation type/reference pairs are incorrect.",
    )

    print("Supported citation types: PASS")

    # ---------------------------------------------------------------
    # 3. Citation ranges
    # ---------------------------------------------------------------
    print("\n[3] Citation range handling...")

    text = (
        "The relevant provisions appear in [Page 14-15] "
        "and [Paragraph 12-14]."
    )

    citations = extractor.extract(text)

    assert_equal(
        len(citations),
        2,
        "Two citation ranges should be extracted.",
    )

    assert_equal(
        citations[0].reference,
        "14-15",
        "Page range was not normalized correctly.",
    )

    assert_equal(
        citations[1].reference,
        "12-14",
        "Paragraph range was not normalized correctly.",
    )

    print("Citation range handling: PASS")

    # ---------------------------------------------------------------
    # 4. Whitespace and case normalization
    # ---------------------------------------------------------------
    print("\n[4] Whitespace and case handling...")

    text = (
        "Evidence [ clause 8.2 ] and "
        "[PAGE 14] and [Section   3.1]."
    )

    citations = extractor.extract(text)

    assert_equal(
        len(citations),
        3,
        "Whitespace/case variants should be recognized.",
    )

    assert_equal(
        citations[0].citation_type,
        "clause",
        "Clause type normalization failed.",
    )

    assert_equal(
        citations[0].reference,
        "8.2",
        "Clause reference normalization failed.",
    )

    assert_equal(
        citations[1].citation_type,
        "page",
        "Page type normalization failed.",
    )

    assert_equal(
        citations[2].reference,
        "3.1",
        "Section reference normalization failed.",
    )

    print("Whitespace and case handling: PASS")

    # ---------------------------------------------------------------
    # 5. Multiple citations and order preservation
    # ---------------------------------------------------------------
    print("\n[5] Multiple-citation order preservation...")

    text = (
        "First [Clause 2.1], then [Page 7], followed by "
        "[Section 4.2], and finally [Paragraph 18]."
    )

    citations = extractor.extract(text)

    actual_order = [
        citation.raw_tag
        for citation in citations
    ]

    expected_order = [
        "[Clause 2.1]",
        "[Page 7]",
        "[Section 4.2]",
        "[Paragraph 18]",
    ]

    assert_equal(
        actual_order,
        expected_order,
        "Citation order was not preserved.",
    )

    print("Multiple-citation order preservation: PASS")

    # ---------------------------------------------------------------
    # 6. No false extraction from ordinary brackets
    # ---------------------------------------------------------------
    print("\n[6] Invalid/ordinary bracket handling...")

    text = (
        "The amount is [USD 50,000]. "
        "The identifier is [E001]. "
        "The note is [important]."
    )

    citations = extractor.extract(text)

    assert_equal(
        citations,
        [],
        "Unsupported bracketed text must not be extracted.",
    )

    print("Invalid/ordinary bracket handling: PASS")

    # ---------------------------------------------------------------
    # 7. Empty input
    # ---------------------------------------------------------------
    print("\n[7] Empty-input handling...")

    assert_equal(
        extractor.extract(""),
        [],
        "Empty text should return no citations.",
    )

    assert_equal(
        extractor.extract("   "),
        [],
        "Whitespace-only text should return no citations.",
    )

    print("Empty-input handling: PASS")

    # ---------------------------------------------------------------
    # 8. JSON-serializable output
    # ---------------------------------------------------------------
    print("\n[8] Structured output validation...")

    text = "See [Clause 8.2] and [Page 14]."

    structured = extractor.extract_as_dicts(text)

    expected_keys = {
        "raw_tag",
        "citation_type",
        "reference",
    }

    if not structured:
        raise AssertionError(
            "Structured citation output should not be empty."
        )

    for item in structured:
        if set(item.keys()) != expected_keys:
            raise AssertionError(
                f"Unexpected citation schema: {item}"
            )

    print("Structured output validation: PASS")

    # ---------------------------------------------------------------
    # Final result
    # ---------------------------------------------------------------
    print("\nAll Task 2 citation extraction checks: PASS")
    print("Deterministic inline citation extraction: PASS")
    print("\nFINAL RESULT: PHASE 10 TASK 2 — PASS")


if __name__ == "__main__":
    main()