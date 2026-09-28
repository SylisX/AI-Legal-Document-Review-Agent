"""
Phase 2 - Task 3

Sentence-aware legal document chunking.

Requirements:
- Maximum 256 BERT tokens per chunk
- Target 40-token overlap
- Never start/end inside a WordPiece word
- Preserve original extracted text
- Preserve page/block/line provenance
- Preserve sentence information
- Use parsed structure as contextual metadata
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from src.logging_config import get_logger


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

INGESTION_PATH = Path("outputs/ingestion_result.json")
STRUCTURE_PATH = Path("outputs/parsed_structure.json")
OUTPUT_PATH = Path("outputs/chunks.json")

TOKENIZER_NAME = "bert-base-uncased"

MAX_TOKENS = 256
OVERLAP_TOKENS = 40

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

# We are using the tokenizer only.
# We are NOT running a BERT model over the full document.
# Raising this value prevents the tokenizer from producing a misleading
# sequence-length warning when tokenizing the complete legal document.
tokenizer.model_max_length = 10**9

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def normalize_line(text: str) -> str:
    """
    Normalize whitespace while preserving the legal wording.
    """
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str) -> list[tuple[int, int, str]]:
    """
    Sentence splitting using conservative legal-document rules.

    Returns:
        (char_start, char_end, sentence_text)

    The splitter:
    - Protects common legal abbreviations.
    - Splits on normal sentence-ending punctuation.
    - Treats repeated PDF source/footer lines as separate units.
    - Preserves original character offsets.
    """

    if not text.strip():
        return []

    protected = text

    abbreviations = [
        "Mr.",
        "Mrs.",
        "Ms.",
        "Dr.",
        "Prof.",
        "Inc.",
        "Ltd.",
        "Co.",
        "Corp.",
        "No.",
        "Nos.",
        "Sec.",
        "Secs.",
        "Art.",
        "Arts.",
        "e.g.",
        "i.e.",
        "etc.",
        "U.S.",
        "U.S.A.",
        "vs.",
    ]

    replacements: dict[str, str] = {}

    for i, abbreviation in enumerate(abbreviations):
        placeholder = f"__ABBR_{i}__"

        protected = protected.replace(
            abbreviation,
            placeholder,
        )

        replacements[placeholder] = abbreviation

    # ---------------------------------------------------------
    # 1. Normal sentence-ending punctuation boundaries
    # ---------------------------------------------------------

    pattern = re.compile(
        r"(?<=[.!?])(?=\s+)"
    )

    boundaries = {
        match.start()
        for match in pattern.finditer(protected)
    }

    # ---------------------------------------------------------
    # 2. Detect PDF source/footer blocks.
    #
    # Example:
    #
    # 7
    # Source: CYBERGY HOLDINGS, INC., 10-Q, 5/20/2014
    #
    # IMPORTANT:
    # Search the ORIGINAL text, not protected text, because
    # abbreviation protection changes "Inc." into a placeholder.
    # ---------------------------------------------------------

    footer_pattern = re.compile(
        r"(?m)"
        r"^(?P<page>\d{1,3})"
        r"\n"
        r"(?P<source>Source:\s*CYBERGY\s+HOLDINGS,\s*INC\.[^\n]*)$"
    )

    for match in footer_pattern.finditer(text):
        page_start = match.start("page")
        source_end = match.end("source")

        boundaries.add(page_start)
        boundaries.add(source_end)

    # ---------------------------------------------------------
    # 3. Build sentence/text units
    # ---------------------------------------------------------

    raw_boundaries = sorted(boundaries)

    sentences: list[tuple[int, int, str]] = []

    start = 0

    for boundary in raw_boundaries:

        boundary = max(
            0,
            min(boundary, len(text)),
        )

        if boundary <= start:
            continue

        actual_start = start
        actual_end = boundary

        # Remove leading whitespace.
        while (
            actual_start < actual_end
            and text[actual_start].isspace()
        ):
            actual_start += 1

        # Remove trailing whitespace.
        while (
            actual_end > actual_start
            and text[actual_end - 1].isspace()
        ):
            actual_end -= 1

        if actual_end > actual_start:

            sentence = text[
                actual_start:actual_end
            ]

            # Restore protected abbreviations.
            for placeholder, abbreviation in replacements.items():
                sentence = sentence.replace(
                    placeholder,
                    abbreviation,
                )

            sentences.append(
                (
                    actual_start,
                    actual_end,
                    sentence,
                )
            )

        start = boundary

    # ---------------------------------------------------------
    # 4. Final text unit
    # ---------------------------------------------------------

    actual_start = max(
        0,
        min(start, len(text)),
    )

    actual_end = len(text)

    while (
        actual_start < actual_end
        and text[actual_start].isspace()
    ):
        actual_start += 1

    while (
        actual_end > actual_start
        and text[actual_end - 1].isspace()
    ):
        actual_end -= 1

    if actual_end > actual_start:

        final = text[
            actual_start:actual_end
        ]

        for placeholder, abbreviation in replacements.items():
            final = final.replace(
                placeholder,
                abbreviation,
            )

        sentences.append(
            (
                actual_start,
                actual_end,
                final,
            )
        )

    return sentences


# ---------------------------------------------------------------------------
# Document construction
# ---------------------------------------------------------------------------

def build_document(
    ingestion: dict[str, Any],
) -> tuple[str, list[dict[str, Any]]]:
    """
    Build one document-level text string from the PyMuPDF ingestion output.

    The function preserves the original extracted line order and records
    character offsets for provenance mapping.

    Expected ingestion structure:

        {
            "pages": [
                {
                    "page_number": ...,
                    "blocks": [
                        {
                            "block_number": ...,
                            "lines": [
                                {
                                    "line_number": ...,
                                    "text": ...
                                }
                            ]
                        }
                    ]
                }
            ]
        }

    Returns:
        document_text:
            Complete extracted document text.

        source_lines:
            Line-level provenance information containing page, block,
            line number and document character offsets.
    """

    pages = ingestion.get(
        "pages",
        [],
    )

    document_parts: list[str] = []

    source_lines: list[dict[str, Any]] = []

    current_char = 0

    for page in pages:

        page_number = page.get(
            "page_number",
            0,
        )

        for block in page.get(
            "blocks",
            [],
        ):

            block_number = block.get(
                "block_number",
                0,
            )

            for line in block.get(
                "lines",
                [],
            ):

                raw_text = line.get(
                    "text",
                    "",
                )

                if not raw_text.strip():
                    continue

                text = raw_text.strip()

                char_start = current_char
                char_end = char_start + len(text)

                source_lines.append(
                    {
                        "page_number": page_number,
                        "block_number": block_number,
                        "line_number": line.get(
                            "line_number",
                            0,
                        ),
                        "text": text,
                        "char_start": char_start,
                        "char_end": char_end,
                    }
                )

                document_parts.append(text)

                # One newline is inserted between extracted lines.
                current_char = char_end + 1

    document_text = "\n".join(
        document_parts
    )

    return (
        document_text,
        source_lines,
    )


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------

def get_provenance(
    char_start: int,
    char_end: int,
    source_lines: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Return all source lines touched by the chunk.
    """

    provenance: list[dict[str, Any]] = []

    for line in source_lines:

        if line["char_end"] <= char_start:
            continue

        if line["char_start"] >= char_end:
            continue

        overlap_start = max(
            char_start,
            line["char_start"],
        )

        overlap_end = min(
            char_end,
            line["char_end"],
        )

        provenance.append(
            {
                "page_number": line["page_number"],
                "block_number": line["block_number"],
                "line_number": line["line_number"],
                "text": line["text"],
                "chunk_char_start": overlap_start,
                "chunk_char_end": overlap_end,
            }
        )

    return provenance


def get_pages(
    provenance: list[dict[str, Any]],
) -> list[int]:
    """
    Return unique page numbers in order.
    """

    pages: list[int] = []

    for item in provenance:

        page = item["page_number"]

        if page not in pages:
            pages.append(page)

    return pages


# ---------------------------------------------------------------------------
# WordPiece boundary helpers
# ---------------------------------------------------------------------------

def is_wordpiece_continuation(
    token: str,
) -> bool:
    """
    True when a token is a continuation of the previous WordPiece word.

    Example:

        notify -> ["not", "##if", "##y"]

    "##if" and "##y" are continuation tokens.
    """

    return token.startswith("##")


def valid_chunk_start(
    token_index: int,
    tokens: list[str],
) -> bool:
    """
    A valid start must not be a WordPiece continuation.

    Punctuation and ordinary words are allowed.
    """

    if token_index <= 0:
        return True

    if token_index >= len(tokens):
        return True

    return not is_wordpiece_continuation(
        tokens[token_index]
    )


def valid_chunk_end(
    end_token_index: int,
    tokens: list[str],
) -> bool:
    """
    A valid exclusive end must not terminate in the middle of a word.

    If the next token starts with ##, the proposed end cuts the word.
    """

    if end_token_index >= len(tokens):
        return True

    return not is_wordpiece_continuation(
        tokens[end_token_index]
    )


def move_start_to_word_boundary(
    desired_start: int,
    tokens: list[str],
) -> int:
    """
    Move a desired chunk start backward until it reaches the beginning
    of a complete WordPiece word.

    This guarantees that chunks never begin with:

        ##y
        ##ify
        etc.
    """

    start = max(
        0,
        desired_start,
    )

    while (
        start > 0
        and not valid_chunk_start(
            start,
            tokens,
        )
    ):
        start -= 1

    return start


def move_end_to_word_boundary(
    desired_end: int,
    start: int,
    tokens: list[str],
) -> int:
    """
    Move a proposed chunk end backward until it is a complete-word
    boundary.

    Never allow the chunk to become empty.
    """

    end = min(
        len(tokens),
        desired_end,
    )

    while (
        end > start
        and not valid_chunk_end(
            end,
            tokens,
        )
    ):
        end -= 1

    return end


# ---------------------------------------------------------------------------
# Sentence boundary helpers
# ---------------------------------------------------------------------------

def sentence_token_boundaries(
    document_text: str,
    token_offsets: list[tuple[int, int]],
) -> list[int]:
    """
    Convert sentence/text-unit character ends into token boundaries.

    Each returned token index represents an exclusive chunk end.
    """

    sentences = split_sentences(
        document_text
    )

    boundaries: set[int] = set()

    for (
        _sentence_start,
        sentence_end,
        _sentence_text,
    ) in sentences:

        best_token_boundary = None

        for token_index, (
            token_start,
            token_end,
        ) in enumerate(token_offsets):

            if token_end <= token_start:
                continue

            if token_end <= sentence_end:
                best_token_boundary = token_index + 1
            else:
                break

        if best_token_boundary is not None:
            boundaries.add(
                best_token_boundary
            )

    return sorted(boundaries)


def sentence_start_token_boundaries(
    document_text: str,
    token_offsets: list[tuple[int, int]],
) -> set[int]:
    """
    Convert sentence/text-unit character starts into token indices.

    These boundaries are used when selecting the start of the next
    chunk so that a chunk does not begin in the middle of a sentence,
    footer, source line, or other extracted text unit.
    """

    sentences = split_sentences(
        document_text
    )

    boundaries: set[int] = {0}

    for (
        sentence_start,
        _sentence_end,
        _sentence_text,
    ) in sentences:

        best_token_start = None

        for token_index, (
            token_start,
            token_end,
        ) in enumerate(token_offsets):

            if token_end <= token_start:
                continue

            if token_start >= sentence_start:

                best_token_start = token_index

                break

        if best_token_start is not None:
            boundaries.add(
                best_token_start
            )

    return boundaries


# ---------------------------------------------------------------------------
# Structural context
# ---------------------------------------------------------------------------

def get_structural_context(
    pages: list[int],
    structural_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Attach structural information for pages touched by this chunk.

    The structural parser is contextual metadata only; it does not
    replace the actual extracted document text.
    """

    result: list[dict[str, Any]] = []

    page_set = set(pages)

    for item in structural_items:

        item_page = item.get(
            "page_number"
        )

        if item_page in page_set:
            result.append(item)

    return result


# ---------------------------------------------------------------------------
# Chunk creation
# ---------------------------------------------------------------------------

def create_chunks(
    document_text: str,
    source_lines: list[dict[str, Any]],
    structural_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Create sentence-aware, word-boundary-safe token chunks.
    """

    encoded = tokenizer(
        document_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
    )

    input_ids = encoded[
        "input_ids"
    ]

    token_offsets = encoded[
        "offset_mapping"
    ]

    tokens = tokenizer.convert_ids_to_tokens(
        input_ids
    )

    total_tokens = len(tokens)

    if total_tokens == 0:
        return []

    # ---------------------------------------------------------------
    # Convert sentence boundaries to token positions.
    # ---------------------------------------------------------------

    sentence_boundaries = sentence_token_boundaries(
        document_text,
        token_offsets,
    )

    sentence_start_boundaries = sentence_start_token_boundaries(
        document_text,
        token_offsets,
    )

    # ---------------------------------------------------------------
    # Map each token to its global sentence/text-unit index.
    # ---------------------------------------------------------------

    sentences = split_sentences(
        document_text
    )

    token_sentence_indices: list[int | None] = [
        None
    ] * total_tokens

    for sentence_index, (
        sentence_start,
        sentence_end,
        _sentence_text,
    ) in enumerate(sentences):

        for token_index, (
            token_start,
            token_end,
        ) in enumerate(token_offsets):

            if token_end <= token_start:
                continue

            if token_end <= sentence_start:
                continue

            if token_start >= sentence_end:
                break

            token_sentence_indices[
                token_index
            ] = sentence_index

    # ---------------------------------------------------------------
    # Create chunks.
    # ---------------------------------------------------------------

    chunks: list[dict[str, Any]] = []

    start_token = 0
    chunk_number = 1

    while start_token < total_tokens:

        # -----------------------------------------------------------
        # 1. Initial maximum window.
        # -----------------------------------------------------------

        maximum_end = min(
            start_token + MAX_TOKENS,
            total_tokens,
        )

        # -----------------------------------------------------------
        # 2. Prefer a sentence/text-unit boundary near maximum.
        #
        # Search backward from the maximum limit.
        # This keeps chunks reasonably full while preserving
        # sentence awareness.
        # -----------------------------------------------------------

        end_token = maximum_end

        sentence_candidates = [
            boundary
            for boundary in sentence_boundaries
            if (
                start_token < boundary
                <= maximum_end
            )
        ]

        if sentence_candidates:

            candidate = max(
                sentence_candidates
            )

            # Avoid creating extremely small chunks merely because
            # a sentence ended early.
            #
            # If the candidate contains at least half the allowed
            # chunk size, use it.
            if (
                candidate - start_token
                >= MAX_TOKENS // 2
            ):
                end_token = candidate

        # -----------------------------------------------------------
        # 3. Ensure the end does not cut through a WordPiece word.
        # -----------------------------------------------------------

        end_token = move_end_to_word_boundary(
            end_token,
            start_token,
            tokens,
        )

        # Safety fallback.
        if end_token <= start_token:

            end_token = maximum_end

            end_token = move_end_to_word_boundary(
                end_token,
                start_token,
                tokens,
            )

        if end_token <= start_token:
            raise RuntimeError(
                "Unable to create a valid legal-document chunk "
                f"starting at token {start_token}."
            )

        # -----------------------------------------------------------
        # 4. Convert token boundaries to original document
        #    character boundaries.
        # -----------------------------------------------------------

        char_start = token_offsets[
            start_token
        ][0]

        char_end = token_offsets[
            end_token - 1
        ][1]

        chunk_text = document_text[
            char_start:char_end
        ]

        # -----------------------------------------------------------
        # 5. Provenance.
        # -----------------------------------------------------------

        provenance = get_provenance(
            char_start,
            char_end,
            source_lines,
        )

        pages = get_pages(
            provenance
        )

        structural_context = get_structural_context(
            pages,
            structural_items,
        )

        # -----------------------------------------------------------
        # 6. Sentence indices.
        # -----------------------------------------------------------

        sentence_indices = sorted(
            {
                sentence_index
                for sentence_index in token_sentence_indices[
                    start_token:end_token
                ]
                if sentence_index is not None
            }
        )

        # -----------------------------------------------------------
        # 7. Store chunk.
        # -----------------------------------------------------------

        chunks.append(
            {
                "chunk_number": chunk_number,
                "document_name": "CybergyHoldingsInc.pdf",
                "text": chunk_text,
                "token_count": end_token - start_token,
                "token_start": start_token,
                "token_end": end_token,
                "char_start": char_start,
                "char_end": char_end,
                "sentence_indices": sentence_indices,
                "pages": pages,
                "provenance": provenance,
                "structural_context": structural_context,
            }
        )

        chunk_number += 1

        # -----------------------------------------------------------
        # 8. Calculate next start.
        #
        # Target:
        #
        #     next_start = current_end - 40
        #
        # But the actual next start is moved backward to the nearest
        # sentence/text-unit boundary at or before that position.
        #
        # This means overlap may be greater than 40 tokens.
        # That is intentional:
        #
        #     semantic boundary > exact overlap
        #
        # The minimum required overlap remains 40 tokens.
        # -----------------------------------------------------------

        if end_token >= total_tokens:
            break

        desired_next_start = max(
            0,
            end_token - OVERLAP_TOKENS,
        )

        # Prefer the nearest sentence/text-unit start at or before
        # the desired overlap position.
        start_candidates = [
            boundary
            for boundary in sentence_start_boundaries
            if (
                start_token < boundary
                <= desired_next_start
            )
        ]

        if start_candidates:
            next_start = max(
                start_candidates
            )
        else:
            next_start = desired_next_start

        # Final WordPiece safety check.
        next_start = move_start_to_word_boundary(
            next_start,
            tokens,
        )

        # Prevent an accidental zero-progress loop.
        if next_start <= start_token:
            next_start = end_token

        start_token = next_start

    return chunks


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_chunks(
    chunks: list[dict[str, Any]],
) -> None:
    """
    Independent validation.

    This deliberately re-tokenizes each final chunk so that validation
    measures what downstream retrieval/classification will actually see.

    Checks:
    - chunks exist
    - each chunk <= 256 tokens
    - no empty chunks
    - no chunk begins with ## WordPiece continuation
    - actual adjacent overlap >= 40 tokens
    """

    if not chunks:
        raise RuntimeError(
            "No chunks were created."
        )

    actual_token_counts: list[int] = []

    # ---------------------------------------------------------------
    # Per-chunk validation.
    # ---------------------------------------------------------------

    for chunk in chunks:

        text = chunk["text"]

        ids = tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
        )["input_ids"]

        actual_count = len(ids)

        actual_token_counts.append(
            actual_count
        )

        if actual_count > MAX_TOKENS:
            raise RuntimeError(
                f"Chunk {chunk['chunk_number']} exceeds "
                f"{MAX_TOKENS} tokens: {actual_count}"
            )

        if not text.strip():
            raise RuntimeError(
                f"Chunk {chunk['chunk_number']} is empty."
            )

        # Never allow a chunk to begin with a WordPiece continuation.
        chunk_tokens = tokenizer.convert_ids_to_tokens(
            ids
        )

        if (
            chunk_tokens
            and chunk_tokens[0].startswith("##")
        ):
            raise RuntimeError(
                f"Chunk {chunk['chunk_number']} begins with "
                f"WordPiece continuation: {chunk_tokens[0]}"
            )

    # ---------------------------------------------------------------
    # Actual overlap validation.
    #
    # Because chunks are extracted from original text and start at
    # complete-word boundaries, independently re-tokenized sequences
    # should now agree with the intended overlap.
    # ---------------------------------------------------------------

    overlaps: list[int] = []

    for i in range(
        len(chunks) - 1
    ):

        previous_tokens = tokenizer(
            chunks[i]["text"],
            add_special_tokens=False,
            truncation=False,
        )["input_ids"]

        next_tokens = tokenizer(
            chunks[i + 1]["text"],
            add_special_tokens=False,
            truncation=False,
        )["input_ids"]

        max_possible = min(
            len(previous_tokens),
            len(next_tokens),
        )

        overlap = 0

        for n in range(
            1,
            max_possible + 1,
        ):

            if (
                previous_tokens[-n:]
                == next_tokens[:n]
            ):
                overlap = n

        overlaps.append(
            overlap
        )

        print(
            f"Chunk {chunks[i]['chunk_number']} -> "
            f"{chunks[i + 1]['chunk_number']}: "
            f"{overlap}"
        )

        if overlap < OVERLAP_TOKENS:
            raise RuntimeError(
                f"Insufficient overlap between chunks "
                f"{chunks[i]['chunk_number']} and "
                f"{chunks[i + 1]['chunk_number']}: "
                f"{overlap} tokens."
            )

    # ---------------------------------------------------------------
    # Validation summary.
    # ---------------------------------------------------------------

    print()
    print("VALIDATION SUMMARY")
    print("------------------")

    print(
        f"Chunks: {len(chunks)}"
    )

    print(
        f"Minimum token count: "
        f"{min(actual_token_counts)}"
    )

    print(
        f"Maximum token count: "
        f"{max(actual_token_counts)}"
    )

    if overlaps:

        print(
            f"Minimum overlap: "
            f"{min(overlaps)}"
        )

        print(
            f"Maximum overlap: "
            f"{max(overlaps)}"
        )

        print(
            f"Pairs with exactly {OVERLAP_TOKENS}-token overlap: "
            f"{sum(x == OVERLAP_TOKENS for x in overlaps)}"
        )

        print(
            f"Pairs with >= {OVERLAP_TOKENS}-token overlap: "
            f"{sum(x >= OVERLAP_TOKENS for x in overlaps)}"
        )

    print()

    print(
        "All chunk validation checks passed."
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:

    # ---------------------------------------------------------------
    # Check required input files.
    # ---------------------------------------------------------------

    if not INGESTION_PATH.exists():
        raise FileNotFoundError(
            f"Missing ingestion output: {INGESTION_PATH}"
        )

    if not STRUCTURE_PATH.exists():
        raise FileNotFoundError(
            f"Missing parser output: {STRUCTURE_PATH}"
        )

    # ---------------------------------------------------------------
    # Load ingestion output.
    # ---------------------------------------------------------------

    with INGESTION_PATH.open(
        "r",
        encoding="utf-8",
    ) as f:

        ingestion = json.load(f)

    # ---------------------------------------------------------------
    # Load parsed structure.
    # ---------------------------------------------------------------

    with STRUCTURE_PATH.open(
        "r",
        encoding="utf-8",
    ) as f:

        structure = json.load(f)

    # ---------------------------------------------------------------
    # Build document text and provenance.
    # ---------------------------------------------------------------

    document_text, source_lines = build_document(
        ingestion
    )

    structural_items = structure.get(
        "structural_items",
        [],
    )

    # ---------------------------------------------------------------
    # Create chunks.
    # ---------------------------------------------------------------

    chunks = create_chunks(
        document_text=document_text,
        source_lines=source_lines,
        structural_items=structural_items,
    )

    # ---------------------------------------------------------------
    # Independent validation before writing final result.
    # ---------------------------------------------------------------

    validate_chunks(
        chunks
    )

    # ---------------------------------------------------------------
    # Build output object.
    # ---------------------------------------------------------------

    output = {
        "document_name": ingestion.get(
            "document_name",
            "CybergyHoldingsInc.pdf",
        ),
        "document_path": ingestion.get(
            "document_path",
            "",
        ),
        "page_count": ingestion.get(
            "page_count",
            0,
        ),
        "tokenizer": TOKENIZER_NAME,
        "max_tokens": MAX_TOKENS,
        "target_overlap_tokens": OVERLAP_TOKENS,
        "chunking_method": (
            "sentence-aware token windows with "
            "WordPiece-safe boundaries"
        ),
        "chunk_count": len(chunks),
        "chunks": chunks,
    }

    # ---------------------------------------------------------------
    # Write output.
    # ---------------------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # ---------------------------------------------------------------
    # Structured application log.
    # ---------------------------------------------------------------

    logger.info(
        "Legal document chunking completed",
        extra={
            "event": "chunking_completed",
            "component": "chunking",
            "document_id": ingestion.get(
                "document_name",
                "CybergyHoldingsInc.pdf",
            ),
        },
    )

    # ---------------------------------------------------------------
    # Console summary.
    # ---------------------------------------------------------------

    print()

    print(
        "Sentence-aware legal document chunking "
        "completed successfully."
    )

    print(
        f"Document: "
        f"{ingestion.get('document_name', 'CybergyHoldingsInc.pdf')}"
    )

    print(
        f"Chunks created: {len(chunks)}"
    )

    print(
        f"Target: {MAX_TOKENS} tokens "
        f"with {OVERLAP_TOKENS}-token minimum overlap"
    )

    print(
        f"Tokenizer: {TOKENIZER_NAME}"
    )

    print(
        f"Output: {OUTPUT_PATH}"
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()