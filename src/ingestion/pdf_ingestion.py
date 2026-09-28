from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

from src.logging_config import get_logger, log_event
import logging


logger = get_logger("egl_r_hv.ingestion")


# ------------------------------------------------------------
# PDF ingestion
# ------------------------------------------------------------

def extract_pdf_structure(pdf_path: str | Path) -> dict[str, Any]:
    """
    Extract structured information from a legal PDF.

    Parameters
    ----------
    pdf_path:
        Path to the PDF document.

    Returns
    -------
    dict
        Structured representation of the document.
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(
            f"Expected a PDF file, received: {pdf_path.suffix}"
        )

    document = fitz.open(pdf_path)

    document_data: dict[str, Any] = {
        "document_name": pdf_path.name,
        "document_path": str(pdf_path),
        "page_count": len(document),
        "pages": [],
    }

    log_event(
        logger,
        logging.INFO,
        "PDF document opened successfully",
        event="document_opened",
        component="ingestion",
    )

    # --------------------------------------------------------
    # Process each page
    # --------------------------------------------------------

    for page_index, page in enumerate(document):

        page_number = page_index + 1

        page_data: dict[str, Any] = {
            "page_number": page_number,
            "width": page.rect.width,
            "height": page.rect.height,
            "text": page.get_text("text"),
            "blocks": [],
            "words": [],
        }

        # ----------------------------------------------------
        # Block + line + span extraction
        # ----------------------------------------------------

        raw_blocks = page.get_text(
            "dict",
            flags=fitz.TEXTFLAGS_TEXT
        )["blocks"]

        for block_index, block in enumerate(raw_blocks):

            # Ignore image blocks
            if block.get("type") != 0:
                continue

            block_data: dict[str, Any] = {
                "block_number": block_index + 1,
                "bbox": block.get("bbox"),
                "lines": [],
            }

            for line_index, line in enumerate(
                block.get("lines", [])
            ):

                line_data: dict[str, Any] = {
                    "line_number": line_index + 1,
                    "bbox": line.get("bbox"),
                    "spans": [],
                    "text": "",
                }

                line_text_parts = []

                for span in line.get("spans", []):

                    span_text = span.get("text", "")

                    span_data = {
                        "text": span_text,
                        "bbox": span.get("bbox"),
                        "font": span.get("font"),
                        "size": span.get("size"),
                        "flags": span.get("flags"),
                    }

                    line_data["spans"].append(span_data)
                    line_text_parts.append(span_text)

                line_data["text"] = "".join(line_text_parts)

                block_data["lines"].append(line_data)

            page_data["blocks"].append(block_data)

        # ----------------------------------------------------
        # Word-level extraction
        # ----------------------------------------------------

        raw_words = page.get_text("words")

        for word_index, word in enumerate(raw_words):

            # PyMuPDF word tuple:
            #
            # x0, y0, x1, y1,
            # word,
            # block_no,
            # line_no,
            # word_no

            x0, y0, x1, y1, text, block_no, line_no, word_no = word

            word_data = {
                "word_number": word_index + 1,
                "text": text,
                "bbox": [x0, y0, x1, y1],
                "block_number": block_no + 1,
                "line_number": line_no + 1,
                "word_number_in_line": word_no + 1,
            }

            page_data["words"].append(word_data)

        document_data["pages"].append(page_data)

        log_event(
            logger,
            logging.INFO,
            "PDF page processed",
            event="page_processed",
            component="ingestion",
            document_id=pdf_path.stem,
        )

    document.close()

    log_event(
        logger,
        logging.INFO,
        "PDF document ingestion completed",
        event="document_ingested",
        component="ingestion",
        document_id=pdf_path.stem,
    )

    return document_data


# ------------------------------------------------------------
# Save extracted structure
# ------------------------------------------------------------

def save_structure(
    document_data: dict[str, Any],
    output_path: str | Path,
) -> None:
    """
    Save extracted document structure as JSON.
    """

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
            document_data,
            file,
            indent=2,
            ensure_ascii=False
        )


# ------------------------------------------------------------
# Command-line test
# ------------------------------------------------------------

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="Extract structured information from a legal PDF."
    )

    parser.add_argument(
        "pdf",
        help="Path to the PDF document"
    )

    parser.add_argument(
        "--output",
        default="outputs/ingestion_result.json",
        help="Output JSON path"
    )

    args = parser.parse_args()

    result = extract_pdf_structure(args.pdf)

    save_structure(
        result,
        args.output
    )

    print()
    print("PDF ingestion completed successfully.")
    print(f"Document: {result['document_name']}")
    print(f"Pages: {result['page_count']}")
    print(f"Output: {args.output}")