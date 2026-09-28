from __future__ import annotations

import argparse
import hashlib
import json
import uuid
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_INPUT_PATH = Path("outputs/chunks.json")
DEFAULT_OUTPUT_PATH = Path("outputs/chunks_with_ids.json")

# Fixed project namespace.
#
# This namespace must NEVER be changed once IDs have been generated,
# otherwise the same chunk would receive a different UUID.
NAMESPACE_UUID = uuid.UUID(
    "6f1c3e3e-8d1e-5a6f-9f5b-4b9e7d3c2a11"
)

UUID_VERSION = 5


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

try:
    from src.logging_config import get_logger

    logger = get_logger(__name__)

except ImportError:
    import logging

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Stable identity helpers
# ---------------------------------------------------------------------------

def canonical_json(value: Any) -> str:
    """
    Convert a Python value into deterministic JSON.

    This ensures that dictionary key ordering does not affect the
    generated UUID.
    """

    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def build_stable_chunk_identity(
    document_name: str,
    chunk: dict[str, Any],
) -> str:
    """
    Build a stable identity string for a chunk.

    The identity intentionally uses immutable information describing
    the chunk's position and content rather than the generated UUID.

    This prevents circular ID generation and makes the result
    reproducible across executions.

    Included fields:
        - document name
        - chunk number
        - chunk text
        - token start
        - token end
        - character start
        - character end
    """

    identity = {
        "document_name": document_name,
        "chunk_number": chunk.get("chunk_number"),
        "text": chunk.get("text", ""),
        "token_start": chunk.get("token_start"),
        "token_end": chunk.get("token_end"),
        "char_start": chunk.get("char_start"),
        "char_end": chunk.get("char_end"),
    }

    return canonical_json(identity)


def generate_chunk_uuid(
    document_name: str,
    chunk: dict[str, Any],
) -> str:
    """
    Generate a deterministic UUIDv5 for one chunk.

    UUIDv5 is based on:
        fixed namespace + stable chunk identity

    Therefore:
        same namespace + same chunk identity
            -> same UUID

        changed chunk identity
            -> different UUID
    """

    stable_identity = build_stable_chunk_identity(
        document_name=document_name,
        chunk=chunk,
    )

    return str(
        uuid.uuid5(
            NAMESPACE_UUID,
            stable_identity,
        )
    )


# ---------------------------------------------------------------------------
# Optional fingerprint
# ---------------------------------------------------------------------------

def calculate_chunk_fingerprint(
    document_name: str,
    chunk: dict[str, Any],
) -> str:
    """
    Calculate a SHA-256 fingerprint of the same stable identity used
    for UUID generation.

    The fingerprint is not used as the chunk ID.

    It provides an additional integrity/debugging value showing exactly
    which stable chunk identity was used to generate the UUID.
    """

    stable_identity = build_stable_chunk_identity(
        document_name=document_name,
        chunk=chunk,
    )

    return hashlib.sha256(
        stable_identity.encode("utf-8")
    ).hexdigest()


# ---------------------------------------------------------------------------
# ID generation
# ---------------------------------------------------------------------------

def assign_chunk_ids(
    chunks: list[dict[str, Any]],
    document_name: str,
) -> list[dict[str, Any]]:
    """
    Return a copy of the chunk records with deterministic UUIDv5 IDs.

    The original chunk information is preserved.
    """

    result: list[dict[str, Any]] = []

    for chunk in chunks:
        updated_chunk = dict(chunk)

        chunk_id = generate_chunk_uuid(
            document_name=document_name,
            chunk=chunk,
        )

        fingerprint = calculate_chunk_fingerprint(
            document_name=document_name,
            chunk=chunk,
        )

        # UUID version validation.
        parsed_uuid = uuid.UUID(chunk_id)

        if parsed_uuid.version != UUID_VERSION:
            raise RuntimeError(
                f"Generated ID for chunk "
                f"{chunk.get('chunk_number')} is not UUIDv5: "
                f"{chunk_id}"
            )

        updated_chunk["chunk_id"] = chunk_id
        updated_chunk["chunk_id_version"] = "UUIDv5"
        updated_chunk["chunk_identity_sha256"] = fingerprint

        result.append(updated_chunk)

    return result


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_uuid_format(
    chunks: list[dict[str, Any]],
) -> None:
    """
    Validate that every chunk contains a valid UUIDv5.
    """

    if not chunks:
        raise RuntimeError("No chunks were provided for UUID validation.")

    for chunk in chunks:
        chunk_number = chunk.get("chunk_number")
        chunk_id = chunk.get("chunk_id")

        if not chunk_id:
            raise RuntimeError(
                f"Chunk {chunk_number} does not contain a chunk_id."
            )

        try:
            parsed_uuid = uuid.UUID(chunk_id)
        except ValueError as exc:
            raise RuntimeError(
                f"Chunk {chunk_number} has an invalid UUID: "
                f"{chunk_id}"
            ) from exc

        if parsed_uuid.version != UUID_VERSION:
            raise RuntimeError(
                f"Chunk {chunk_number} does not contain a UUIDv5: "
                f"{chunk_id}"
            )


def validate_unique_ids(
    chunks: list[dict[str, Any]],
) -> None:
    """
    Confirm that every chunk has a unique ID.
    """

    ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    unique_ids = set(ids)

    if len(ids) != len(unique_ids):
        duplicates = sorted(
            {
                chunk_id
                for chunk_id in ids
                if ids.count(chunk_id) > 1
            }
        )

        raise RuntimeError(
            "Duplicate chunk IDs detected: "
            f"{duplicates}"
        )


def validate_determinism(
    original_chunks: list[dict[str, Any]],
    document_name: str,
    assigned_chunks: list[dict[str, Any]],
) -> None:
    """
    Re-generate all IDs from the original chunk information and verify
    that every generated ID exactly matches the first generation.

    This is the key Task 4 determinism test.
    """

    regenerated_chunks = assign_chunk_ids(
        chunks=original_chunks,
        document_name=document_name,
    )

    if len(regenerated_chunks) != len(assigned_chunks):
        raise RuntimeError(
            "Determinism validation failed: regenerated chunk count "
            "does not match the original result."
        )

    mismatches: list[dict[str, Any]] = []

    for first_run, second_run in zip(
        assigned_chunks,
        regenerated_chunks,
    ):
        first_id = first_run["chunk_id"]
        second_id = second_run["chunk_id"]

        if first_id != second_id:
            mismatches.append(
                {
                    "chunk_number": first_run.get("chunk_number"),
                    "first_run_id": first_id,
                    "second_run_id": second_id,
                }
            )

    if mismatches:
        raise RuntimeError(
            "UUID determinism validation failed. "
            f"Mismatches: {mismatches}"
        )

    print(
        "Determinism test: PASS "
        f"({len(assigned_chunks)} IDs reproduced exactly)"
    )


def validate_id_integrity(
    original_chunks: list[dict[str, Any]],
    assigned_chunks: list[dict[str, Any]],
    document_name: str,
) -> None:
    """
    Verify that IDs stored in the output correspond exactly to the
    original chunk identity information.
    """

    for original, assigned in zip(
        original_chunks,
        assigned_chunks,
    ):
        expected_id = generate_chunk_uuid(
            document_name=document_name,
            chunk=original,
        )

        if assigned["chunk_id"] != expected_id:
            raise RuntimeError(
                "Chunk ID integrity validation failed for chunk "
                f"{original.get('chunk_number')}."
            )

        expected_fingerprint = calculate_chunk_fingerprint(
            document_name=document_name,
            chunk=original,
        )

        if assigned["chunk_identity_sha256"] != expected_fingerprint:
            raise RuntimeError(
                "Chunk fingerprint validation failed for chunk "
                f"{original.get('chunk_number')}."
            )


# ---------------------------------------------------------------------------
# Input/output
# ---------------------------------------------------------------------------

def load_chunks(
    input_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Load the Task 3 chunks.json file.
    """

    if not input_path.exists():
        raise FileNotFoundError(
            f"Missing chunking output: {input_path}"
        )

    with input_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise RuntimeError(
            "Invalid chunks.json format: expected a JSON object."
        )

    chunks = data.get("chunks")

    if not isinstance(chunks, list):
        raise RuntimeError(
            "Invalid chunks.json format: 'chunks' must be a list."
        )

    if not chunks:
        raise RuntimeError(
            "The chunks.json file contains no chunks."
        )

    return data, chunks


def save_output(
    output_path: Path,
    output: dict[str, Any],
) -> None:
    """
    Save the UUID-enriched chunk data.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            output,
            file,
            indent=2,
            ensure_ascii=False,
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Execute Phase 2 - Task 4.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Generate deterministic UUIDv5 IDs for legal-document chunks."
        )
    )

    parser.add_argument(
        "input_path",
        nargs="?",
        default=str(DEFAULT_INPUT_PATH),
        help="Path to chunks.json",
    )

    parser.add_argument(
        "output_path",
        nargs="?",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Path for chunks_with_ids.json",
    )

    args = parser.parse_args()

    input_path = Path(args.input_path)
    output_path = Path(args.output_path)

    print()
    print("PHASE 2 - TASK 4")
    print("----------------")
    print("Deterministic UUIDv5 Chunk Identification")
    print()

    # ---------------------------------------------------------------
    # 1. Load Task 3 output.
    # ---------------------------------------------------------------

    data, original_chunks = load_chunks(
        input_path=input_path,
    )

    document_name = data.get(
        "document_name",
        "CybergyHoldingsInc.pdf",
    )

    print(f"Input: {input_path}")
    print(f"Document: {document_name}")
    print(f"Chunks loaded: {len(original_chunks)}")
    print()

    # ---------------------------------------------------------------
    # 2. Generate IDs.
    # ---------------------------------------------------------------

    chunks_with_ids = assign_chunk_ids(
        chunks=original_chunks,
        document_name=document_name,
    )

    # ---------------------------------------------------------------
    # 3. Validate UUID format.
    # ---------------------------------------------------------------

    validate_uuid_format(
        chunks=chunks_with_ids,
    )

    print(
        f"UUID format validation: PASS "
        f"(UUIDv{UUID_VERSION})"
    )

    # ---------------------------------------------------------------
    # 4. Validate uniqueness.
    # ---------------------------------------------------------------

    validate_unique_ids(
        chunks=chunks_with_ids,
    )

    print(
        f"Uniqueness validation: PASS "
        f"({len(chunks_with_ids)} unique IDs)"
    )

    # ---------------------------------------------------------------
    # 5. Validate integrity.
    # ---------------------------------------------------------------

    validate_id_integrity(
        original_chunks=original_chunks,
        assigned_chunks=chunks_with_ids,
        document_name=document_name,
    )

    print("ID integrity validation: PASS")

    # ---------------------------------------------------------------
    # 6. Validate deterministic regeneration.
    # ---------------------------------------------------------------

    validate_determinism(
        original_chunks=original_chunks,
        document_name=document_name,
        assigned_chunks=chunks_with_ids,
    )

    # ---------------------------------------------------------------
    # 7. Build final output.
    # ---------------------------------------------------------------

    output = dict(data)

    output["chunk_id_method"] = (
        "Deterministic UUIDv5 using a fixed project namespace "
        "and stable chunk identity"
    )

    output["chunk_id_namespace"] = str(
        NAMESPACE_UUID
    )

    output["chunk_id_version"] = UUID_VERSION

    output["chunk_id_identity_fields"] = [
        "document_name",
        "chunk_number",
        "text",
        "token_start",
        "token_end",
        "char_start",
        "char_end",
    ]

    output["chunk_id_count"] = len(chunks_with_ids)

    output["chunk_ids_unique"] = True

    output["chunk_ids_deterministic"] = True

    output["chunks"] = chunks_with_ids

    # ---------------------------------------------------------------
    # 8. Save final result.
    # ---------------------------------------------------------------

    save_output(
        output_path=output_path,
        output=output,
    )

    # ---------------------------------------------------------------
    # 9. Print sample IDs for development evidence.
    # ---------------------------------------------------------------

    print()
    print("SAMPLE CHUNK IDs")
    print("----------------")

    sample_indices = [
        0,
        1,
        2,
        len(chunks_with_ids) - 1,
    ]

    already_printed: set[int] = set()

    for index in sample_indices:
        if index in already_printed:
            continue

        already_printed.add(index)

        chunk = chunks_with_ids[index]

        print(
            f"Chunk {chunk['chunk_number']}: "
            f"{chunk['chunk_id']}"
        )

    # ---------------------------------------------------------------
    # 10. Final summary.
    # ---------------------------------------------------------------

    print()
    print("TASK 4 VALIDATION SUMMARY")
    print("-------------------------")
    print(f"Chunks processed: {len(chunks_with_ids)}")
    print(f"UUID version: {UUID_VERSION}")
    print(f"Unique IDs: {len(set(c['chunk_id'] for c in chunks_with_ids))}")
    print("Deterministic IDs: PASS")
    print("UUID format: PASS")
    print("Uniqueness: PASS")
    print("Integrity: PASS")
    print(f"Output: {output_path}")
    print()
    print(
        "Phase 2 - Task 4 deterministic chunk identification "
        "completed successfully."
    )

    logger.info(
        "Deterministic chunk ID generation completed",
        extra={
            "event": "chunk_ids_completed",
            "component": "chunk_ids",
            "document_id": document_name,
            "chunk_count": len(chunks_with_ids),
            "uuid_version": UUID_VERSION,
        },
    )


if __name__ == "__main__":
    main()