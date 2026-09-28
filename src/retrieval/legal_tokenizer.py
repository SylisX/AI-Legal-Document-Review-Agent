from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import spacy


DEFAULT_INPUT = Path("outputs/chunks_with_metadata.json")


# ---------------------------------------------------------
# LEGAL DEFINED-TERM PATTERNS
# ---------------------------------------------------------

# Matches quoted legal defined terms such as:
# "Indemnified Party"
# "Force Majeure"
# "Agreement"
# "Confidential Information"

DEFINED_TERM_PATTERN = re.compile(
    r'["“]([^"”\n]{1,120})["”]'
)


# Legal phrases frequently written as multi-word capitalized
# defined terms without quotation marks.
CAPITALIZED_TERM_PATTERN = re.compile(
    r"\b"
    r"(?:[A-Z][A-Za-z0-9/&.-]*"
    r"(?:\s+[A-Z][A-Za-z0-9/&.-]*){1,5})"
    r"\b"
)


# ---------------------------------------------------------
# SPACY MODEL
# ---------------------------------------------------------

def load_spacy_model():
    """
    Load a lightweight English spaCy pipeline.

    The tokenizer is the important component for this task;
    no statistical NLP pipeline is required.
    """

    try:
        return spacy.blank("en")
    except Exception as exc:
        raise RuntimeError(
            "Unable to initialize spaCy English tokenizer."
        ) from exc


# ---------------------------------------------------------
# TEXT NORMALIZATION
# ---------------------------------------------------------

def normalize_whitespace(text: str) -> str:
    """
    Normalize repeated whitespace while preserving the
    actual wording of the legal text.
    """

    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------
# DEFINED TERM EXTRACTION
# ---------------------------------------------------------

def extract_defined_terms(text: str) -> list[str]:
    """
    Extract likely legal defined terms.

    Priority is given to explicitly quoted definitions.
    Capitalized multi-word expressions are also detected.

    Duplicates are removed while preserving order.
    """

    terms: list[str] = []
    seen: set[str] = set()

    # -----------------------------------------------------
    # Explicitly quoted terms
    # -----------------------------------------------------

    for match in DEFINED_TERM_PATTERN.finditer(text):
        term = normalize_whitespace(match.group(1))

        if not term:
            continue

        if term not in seen:
            seen.add(term)
            terms.append(term)

    # -----------------------------------------------------
    # Capitalized multi-word terms
    # -----------------------------------------------------

    for match in CAPITALIZED_TERM_PATTERN.finditer(text):
        term = normalize_whitespace(match.group(0))

        if not term:
            continue

        words = term.split()

        # Avoid treating ordinary long sentences as
        # defined terms.
        if len(words) < 2 or len(words) > 6:
            continue

        if term not in seen:
            seen.add(term)
            terms.append(term)

    return terms


# ---------------------------------------------------------
# PLACEHOLDER PROTECTION
# ---------------------------------------------------------

def protect_defined_terms(
    text: str,
) -> tuple[str, dict[str, str]]:
    """
    Replace defined terms temporarily with single-token
    placeholders so spaCy does not split the phrase.

    Example:

        "Indemnified Party"

    becomes internally:

        LEGALTERM00000TOKEN

    The original phrase is restored after tokenization.
    """

    terms = extract_defined_terms(text)

    replacements: dict[str, str] = {}

    protected_text = text

    # Longest phrases first prevents a shorter term from
    # interfering with a longer legal phrase.
    terms = sorted(
        terms,
        key=len,
        reverse=True,
    )

    for index, term in enumerate(terms):
        placeholder = f"LEGALTERM{index:05d}TOKEN"

        pattern = re.compile(
            re.escape(term)
        )

        if pattern.search(protected_text):
            protected_text = pattern.sub(
                placeholder,
                protected_text,
            )

            replacements[placeholder] = term

    return protected_text, replacements


# ---------------------------------------------------------
# LEGAL TOKENIZATION
# ---------------------------------------------------------

def legal_tokenize(
    text: str,
    nlp=None,
) -> list[str]:
    """
    Tokenize legal text while preserving defined terms.

    Examples:

        "Indemnified Party"
        "Force Majeure"
        "Confidential Information"

    remain single logical tokens.
    """

    if not isinstance(text, str):
        raise TypeError(
            "legal_tokenize() expects text to be a string."
        )

    if nlp is None:
        nlp = load_spacy_model()

    text = normalize_whitespace(text)

    if not text:
        return []

    protected_text, replacements = protect_defined_terms(
        text
    )

    doc = nlp(protected_text)

    tokens: list[str] = []

    for token in doc:
        value = token.text.strip()

        if not value:
            continue

        # Restore protected legal defined terms.
        if value in replacements:
            tokens.append(
                replacements[value]
            )
        else:
            tokens.append(value)

    return tokens


# ---------------------------------------------------------
# BM25-FRIENDLY TOKENIZATION
# ---------------------------------------------------------

def legal_tokenize_for_bm25(
    text: str,
    nlp=None,
) -> list[str]:
    """
    Tokenize legal text for BM25 retrieval.

    Defined legal terms such as:

        "Indemnified Party"
        "Force Majeure"
        "Confidential Information"

    remain intact as single logical tokens.

    This function currently delegates to the main legal
    tokenizer. BM25 index construction belongs to the
    subsequent retrieval task.
    """

    return legal_tokenize(
        text,
        nlp=nlp,
    )


# ---------------------------------------------------------
# SELF-TEST
# ---------------------------------------------------------

def run_self_test() -> None:
    """
    Verify that important legal defined terms remain intact.
    """

    nlp = load_spacy_model()

    test_cases = [
        (
            'The "Indemnified Party" shall provide notice '
            'to the "Indemnifying Party".',
            [
                "Indemnified Party",
                "Indemnifying Party",
            ],
        ),
        (
            'Neither party shall be liable for events of '
            '"Force Majeure".',
            [
                "Force Majeure",
            ],
        ),
        (
            'The "Confidential Information" shall remain '
            'the property of the Disclosing Party.',
            [
                "Confidential Information",
            ],
        ),
        (
            "This Agreement is governed by applicable law.",
            [],
        ),
    ]

    print()
    print("LEGAL TOKENIZER SELF-TEST")
    print("-------------------------")

    for index, (
        text,
        expected_defined_terms,
    ) in enumerate(
        test_cases,
        start=1,
    ):
        tokens = legal_tokenize_for_bm25(
            text,
            nlp=nlp,
        )

        print()
        print(f"TEST {index}")
        print("Input:")
        print(text)

        print()
        print("Tokens:")
        print(tokens)

        if not isinstance(tokens, list):
            raise AssertionError(
                "Tokenizer must return a list of tokens."
            )

        for term in expected_defined_terms:
            if term not in tokens:
                raise AssertionError(
                    f"Defined term '{term}' was split."
                )

    print()
    print("Defined-term preservation: PASS")
    print("Tokenizer self-test: PASS")


# ---------------------------------------------------------
# CHUNK INSPECTION
# ---------------------------------------------------------

def inspect_chunk_file(
    path: Path,
) -> None:
    """
    Inspect an existing chunk JSON file without modifying it.

    This is intentionally diagnostic only. BM25 index
    construction belongs to the subsequent retrieval task.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Chunk file not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data: Any = json.load(file)

    print()
    print("CHUNK FILE INSPECTION")
    print("---------------------")
    print(f"Input: {path}")
    print(
        f"Type: {type(data).__name__}"
    )

    if isinstance(data, dict):
        print("Top-level keys:")

        for key in data.keys():
            print(f"  - {key}")

    elif isinstance(data, list):
        print(
            f"Chunk count: {len(data)}"
        )

        if data:
            print()
            print("First chunk keys:")

            first = data[0]

            if isinstance(first, dict):
                for key in first.keys():
                    print(f"  - {key}")

            print()
            print("First chunk sample:")

            print(
                json.dumps(
                    first,
                    indent=2,
                    ensure_ascii=False,
                )[:3000]
            )


# ---------------------------------------------------------
# CLI
# ---------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Legal tokenizer for sparse BM25 retrieval."
        )
    )

    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run tokenizer preservation tests.",
    )

    parser.add_argument(
        "--inspect",
        nargs="?",
        const=str(DEFAULT_INPUT),
        help=(
            "Inspect a chunk JSON file. "
            "Defaults to outputs/chunks_with_metadata.json."
        ),
    )

    args = parser.parse_args()

    if args.self_test:
        run_self_test()

    if args.inspect:
        inspect_chunk_file(
            Path(args.inspect)
        )

    if not args.self_test and not args.inspect:
        parser.print_help()


if __name__ == "__main__":
    main()