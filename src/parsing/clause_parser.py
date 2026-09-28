from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from src.logging_config import get_logger, log_event


logger = get_logger("egl_r_hv.parsing")


# ============================================================
# SECTION / CLAUSE PATTERNS
# ============================================================

PATTERNS = {

    # Examples:
    # 1. Definitions
    # 12. Confidentiality
    "numeric_section": re.compile(
        r"^\s*(\d{1,3})[\.\)]\s+(.+?)\s*$",
        re.IGNORECASE
    ),

    # Examples:
    # 1.1 Term
    # 2.3 Confidential Information
    "decimal_clause": re.compile(
        r"^\s*(\d{1,3}\.\d{1,3}(?:\.\d{1,3})*)[\.\)]?\s+(.+?)\s*$",
        re.IGNORECASE
    ),

    # --------------------------------------------------------
    # Standalone section identifiers
    #
    # The PDF extraction may place section numbers in their
    # own block/line, separate from the actual heading text.
    #
    # Examples:
    # 1.
    # 2.
    # 3.
    # 2.1
    # 2.2
    # 18.1
    #
    # A trailing period is required for simple numeric
    # sections so that page numbers such as "1", "2", "3"
    # are not classified as sections.
    # --------------------------------------------------------
    "standalone_section_identifier": re.compile(
        r"^\s*(\d{1,3}\.)\s*$"
    ),

    # Standalone decimal section identifiers.
    #
    # Examples:
    # 2.1
    # 2.2
    # 3.10
    # 18.3
    "standalone_decimal_identifier": re.compile(
        r"^\s*(\d{1,3}(?:\.\d{1,3})+)\s*$"
    ),

    # Examples:
    # (a) Payment
    # (b) Confidentiality
    "lowercase_letter": re.compile(
        r"^\s*\(([a-z])\)\s+(.+?)\s*$",
        re.IGNORECASE
    ),

    # Examples:
    # (i) The receiving party...
    # (ii) The disclosing party...
    "roman_numeral": re.compile(
        r"^\s*\((i{1,3}|iv|v|vi{0,3}|ix|x{0,3})\)\s+(.+?)\s*$",
        re.IGNORECASE
    ),

    # Examples:
    # A. Definitions
    # B. Obligations
    "capital_letter_section": re.compile(
        r"^\s*([A-Z])[\.\)]\s+(.+?)\s*$"
    ),

    # Examples:
    # ARTICLE I
    # ARTICLE 1
    # ARTICLE IV — CONFIDENTIALITY
    "article": re.compile(
        r"^\s*ARTICLE\s+([IVXLCDM]+|\d+)"
        r"(?:\s*[-.:]\s*(.+))?\s*$",
        re.IGNORECASE
    ),

    # Common standalone legal headings.
    #
    # These are deliberately limited so ordinary sentences
    # are not incorrectly classified as headings.
    "named_heading": re.compile(
        r"^\s*(DEFINITIONS?|"
        r"CONFIDENTIALITY|"
        r"CONFIDENTIAL INFORMATION|"
        r"TERM|"
        r"TERM AND TERMINATION|"
        r"TERMINATION|"
        r"REPRESENTATIONS AND WARRANTIES|"
        r"WARRANTIES|"
        r"INDEMNIFICATION|"
        r"LIMITATION OF LIABILITY|"
        r"GOVERNING LAW|"
        r"DISPUTE RESOLUTION|"
        r"ASSIGNMENT|"
        r"NOTICES?|"
        r"FORCE MAJEURE|"
        r"ENTIRE AGREEMENT|"
        r"SEVERABILITY|"
        r"AMENDMENTS?|"
        r"NON[- ]SOLICITATION|"
        r"NON[- ]COMPETE|"
        r"INTELLECTUAL PROPERTY|"
        r"DATA PROTECTION|"
        r"PRIVACY|"
        r"GENERAL PROVISIONS?)"
        r"\s*$",
        re.IGNORECASE
    ),

    # Schedule / appendix headings.
    #
    # Examples:
    # SCHEDULE A
    # SCHEDULE 1
    # SCHEDULE II
    "schedule_heading": re.compile(
        r"^\s*SCHEDULE\s+([A-Z]|\d{1,3}|[IVXLCDM]+)"
        r"(?:\s*[-.:]\s*(.+))?\s*$",
        re.IGNORECASE
    ),

    # Common descriptive legal section labels that may contain
    # mixed-case words or end with a period.
    #
    # Examples:
    # Technology DESCRIPTION AND PRICING.
    "descriptive_heading": re.compile(
        r"^\s*(TECHNOLOGY\s+DESCRIPTION\s+AND\s+PRICING)\.?\s*$",
        re.IGNORECASE
    ),
}


# ============================================================
# Heading detection
# ============================================================

def classify_line(
    line: str,
    line_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    
    """
    Determine whether a line represents a legal section,
    clause, subclause, or heading.

    Returns a structured classification.
    """

    original = line
    text = line.strip()
    line_context = line_context or {}

    result = {
        "text": original,
        "normalized_text": text,
        "is_structural": False,
        "structure_type": None,
        "identifier": None,
        "title": None,
    }

    if not text:
        return result

        # --------------------------------------------------------
    # Standalone decimal section identifier
    #
    # The PDF may extract identifiers such as "2.1" or "18.3"
    # as their own line/block.
    # --------------------------------------------------------

    match = PATTERNS["standalone_decimal_identifier"].match(text)

    if match:
        result.update({
            "is_structural": True,
            "structure_type": "decimal_section_identifier",
            "identifier": match.group(1),
            "title": None,
        })
        return result

    # --------------------------------------------------------
    # Standalone numeric section identifier
    #
    # Examples:
    # 1.
    # 2.
    # 3.
    #
    # The period prevents ordinary page numbers from being
    # classified as legal sections.
    # --------------------------------------------------------

    match = PATTERNS["standalone_section_identifier"].match(text)

    if match:
        result.update({
            "is_structural": True,
            "structure_type": "section_identifier",
            "identifier": match.group(1).rstrip("."),
            "title": None,
        })
        return result

    # --------------------------------------------------------
    # Decimal clause must be checked before numeric section.
    # --------------------------------------------------------

    match = PATTERNS["decimal_clause"].match(text)

    if match:
        result.update({
            "is_structural": True,
            "structure_type": "decimal_clause",
            "identifier": match.group(1),
            "title": match.group(2).strip(),
        })
        return result

    # --------------------------------------------------------
    # Numeric section
    # --------------------------------------------------------

    match = PATTERNS["numeric_section"].match(text)

    if match:
        result.update({
            "is_structural": True,
            "structure_type": "numeric_section",
            "identifier": match.group(1),
            "title": match.group(2).strip(),
        })
        return result

    # --------------------------------------------------------
    # Article
    # --------------------------------------------------------

    match = PATTERNS["article"].match(text)

    if match:
        result.update({
            "is_structural": True,
            "structure_type": "article",
            "identifier": match.group(1),
            "title": (
                match.group(2).strip()
                if match.group(2)
                else None
            ),
        })
        return result

    # --------------------------------------------------------
    # Lowercase letter subsection
    # --------------------------------------------------------

    match = PATTERNS["lowercase_letter"].match(text)

    if match:
        result.update({
            "is_structural": True,
            "structure_type": "letter_subsection",
            "identifier": match.group(1),
            "title": match.group(2).strip(),
        })
        return result

    # --------------------------------------------------------
    # Roman numeral subsection
    # --------------------------------------------------------

    match = PATTERNS["roman_numeral"].match(text)

    if match:
        result.update({
            "is_structural": True,
            "structure_type": "roman_subsection",
            "identifier": match.group(1),
            "title": match.group(2).strip(),
        })
        return result

    # --------------------------------------------------------
    # Capital letter section
    # --------------------------------------------------------

    match = PATTERNS["capital_letter_section"].match(text)

    if match:
        result.update({
            "is_structural": True,
            "structure_type": "capital_letter_section",
            "identifier": match.group(1),
            "title": match.group(2).strip(),
        })
        return result

    # --------------------------------------------------------
    # Known legal heading
    # --------------------------------------------------------

    match = PATTERNS["named_heading"].match(text)

    if match:
        result.update({
            "is_structural": True,
            "structure_type": "named_heading",
            "title": match.group(1).strip(),
        })
        return result

    # --------------------------------------------------------
    # Schedule / appendix heading
    # --------------------------------------------------------

    match = PATTERNS["schedule_heading"].match(text)

    if match:
        result.update({
            "is_structural": True,
            "structure_type": "schedule_heading",
            "identifier": match.group(1).strip(),
            "title": (
                match.group(2).strip()
                if match.group(2)
                else None
            ),
        })
        return result

    # --------------------------------------------------------
    # Descriptive legal heading
    # --------------------------------------------------------

    match = PATTERNS["descriptive_heading"].match(text)

    if match:
        result.update({
            "is_structural": True,
            "structure_type": "descriptive_heading",
            "title": text.rstrip(".").strip(),
        })
        return result

        # --------------------------------------------------------
    # Conservative formatting/layout-based heading heuristic
    #
    # ALL-CAPS text alone is NOT sufficient evidence of a
    # legal heading.
    #
    # We use:
    #   1. Text characteristics
    #   2. Font formatting
    #   3. Font size
    #   4. Horizontal alignment
    #   5. Heading punctuation
    #
    # This is intentionally conservative so table cells,
    # signature labels, and ordinary ALL-CAPS sentence
    # fragments are not treated as headings.
    # --------------------------------------------------------

    spans = line_context.get("spans", [])

    if (
        len(text) <= 100
        and 1 <= len(text.split()) <= 12
        and text.upper() == text
        and any(char.isalpha() for char in text)
        and spans
    ):
        span_sizes = [
            float(span.get("size", 0))
            for span in spans
            if span.get("size") is not None
        ]

        has_bold_font = any(
            "bold" in str(span.get("font", "")).lower()
            for span in spans
        )

        max_font_size = max(span_sizes, default=0)
        line_bbox = line_context.get("bbox", [])

        if len(line_bbox) == 4:
            x0, y0, x1, y1 = line_bbox
            line_center = (x0 + x1) / 2
            page_width = float(line_context.get("page_width", 0) or 0)
            page_center = page_width / 2 if page_width > 0 else 306.0
            is_centered = abs(line_center - page_center) <= 35

            # ------------------------------------------------
            # Case 1: Large, bold title-style heading
            #
            # A document title may be visually offset rather than
            # mathematically centered in the PDF coordinate space.
            #
            # Strong title evidence:
            #   - ALL-CAPS text
            #   - Bold formatting
            #   - Large font size
            #   - Multiple words
            #
            # Example:
            # MARKETING AFFILIATE AGREEMENT
            # ------------------------------------------------
            if (
                has_bold_font
                and max_font_size >= 16
                and len(text.split()) >= 2
            ):
                result.update({
                    "is_structural": True,
                    "structure_type": "document_title",
                    "title": text,
                })
                return result

            # ------------------------------------------------
            # Case 2: Large, bold, centered heading
            #
            # Used for headings that are not necessarily the
            # document title but have strong centered formatting.
            # ------------------------------------------------
            if (
                has_bold_font
                and max_font_size >= 12
                and is_centered
                and len(text.split()) >= 2
            ):
                result.update({
                    "is_structural": True,
                    "structure_type": "uppercase_heading",
                    "title": text,
                })
                return result

            # ------------------------------------------------
            # Case 3: Small bold legal section label
            #
            # Examples:
            # SERVICE FEE.
            # TERMS.
            # TERRITORY.
            #
            # The final period is important because it helps
            # distinguish these labels from table cells such
            # as COMPANY, MA, PURCHASE, QUOTA, etc.
            # ------------------------------------------------
            if (
                has_bold_font
                and max_font_size >= 9
                and text.endswith(".")
                and len(text.split()) <= 8
            ):
                result.update({
                    "is_structural": True,
                    "structure_type": "uppercase_heading",
                    "title": text,
                })
                return result

    return result


# ============================================================
# Parse ingested document
# ============================================================

def parse_document_structure(
    document_data: dict[str, Any]
) -> dict[str, Any]:
    """
    Add structural section/clause information to an
    already-ingested PDF representation.
    """

    structural_items: list[dict[str, Any]] = []

    for page in document_data.get("pages", []):

        page_number = page["page_number"]

        for block in page.get("blocks", []):

            block_number = block["block_number"]

            for line in block.get("lines", []):

                line_number = line["line_number"]
                text = line.get("text", "")

                classification = classify_line(
                    text,
                    line_context={
                        **line,
                        "page_width": page.get("width", 0),
                    },
                )

                if classification["is_structural"]:

                    item = {
                        "page_number": page_number,
                        "block_number": block_number,
                        "line_number": line_number,
                        **classification,
                        "bbox": line.get("bbox"),
                    }

                    structural_items.append(item)

                    log_event(
                        logger,
                        logging.INFO,
                        "Legal structural element detected",
                        event="structure_detected",
                        component="parsing",
                    )

    result = {
        "document_name": document_data.get(
            "document_name"
        ),
        "page_count": document_data.get(
            "page_count"
        ),
        "structural_items": structural_items,
        "structural_item_count": len(structural_items),
    }

    log_event(
        logger,
        logging.INFO,
        "Legal document structure parsing completed",
        event="structure_parsing_completed",
        component="parsing",
    )

    return result


# ============================================================
# Save parsed structure
# ============================================================

def save_parsed_structure(
    parsed_data: dict[str, Any],
    output_path: str | Path,
) -> None:

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            parsed_data,
            file,
            indent=2,
            ensure_ascii=False
        )


# ============================================================
# Command-line execution
# ============================================================

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Recognize legal sections and clauses "
            "from an ingested PDF structure."
        )
    )

    parser.add_argument(
        "input_json",
        help="Path to ingestion_result.json"
    )

    parser.add_argument(
        "--output",
        default="outputs/parsed_structure.json",
        help="Path for parsed output JSON"
    )

    args = parser.parse_args()

    input_path = Path(args.input_json)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input JSON not found: {input_path}"
        )

    with input_path.open(
        "r",
        encoding="utf-8"
    ) as file:
        document_data = json.load(file)

    parsed = parse_document_structure(
        document_data
    )

    save_parsed_structure(
        parsed,
        args.output
    )

    print()
    print(
        "Legal structure parsing completed successfully."
    )
    print(
        f"Structural elements detected: "
        f"{parsed['structural_item_count']}"
    )
    print(
        f"Output: {args.output}"
    )