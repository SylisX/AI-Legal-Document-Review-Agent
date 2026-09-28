from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


DEFAULT_INPUT = Path("outputs/benchmark_schema.json")
DEFAULT_OUTPUT = Path("outputs/benchmark_splits.json")

SPLIT_VERSION = "eglrb-contract-split-v1"
RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Input JSON not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object: {path}")

    return data


def save_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )


def deterministic_key(document_id: str) -> str:
    """
    Generate a deterministic ordering key.

    The seed is included explicitly so that the split remains
    reproducible and can be changed deliberately in a future
    benchmark version.
    """

    value = f"{RANDOM_SEED}|{document_id}"

    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def validate_input(data: dict[str, Any]) -> None:
    required = [
        "documents",
        "clause_spans",
        "questions",
        "ground_truth_answers",
        "citations",
        "risks",
    ]

    for field in required:
        if field not in data:
            raise RuntimeError(
                f"Benchmark schema is missing required field: {field}"
            )

        if not isinstance(data[field], list):
            raise RuntimeError(
                f"Benchmark schema field '{field}' must be a list."
            )

    if len(data["documents"]) != 510:
        raise RuntimeError(
            f"Expected 510 documents, got {len(data['documents'])}."
        )

    if len(data["questions"]) != 20910:
        raise RuntimeError(
            f"Expected 20910 questions, got {len(data['questions'])}."
        )


def build_document_index(
    documents: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}

    for document in documents:
        document_id = document.get("document_id")

        if not isinstance(document_id, str) or not document_id:
            raise RuntimeError(
                "Document is missing a valid document_id."
            )

        if document_id in index:
            raise RuntimeError(
                f"Duplicate document_id detected: {document_id}"
            )

        index[document_id] = document

    return index


def calculate_split_counts(
    document_count: int,
) -> tuple[int, int, int]:
    """
    Calculate deterministic train/validation/test counts.

    For 510 contracts this produces:
        train      = 357
        validation = 76
        test       = 77
    """

    train_count = int(document_count * TRAIN_RATIO)
    validation_count = int(
        document_count * VALIDATION_RATIO
    )

    test_count = (
        document_count
        - train_count
        - validation_count
    )

    return (
        train_count,
        validation_count,
        test_count,
    )


def assign_documents(
    documents: list[dict[str, Any]],
) -> dict[str, str]:
    """
    Assign every document to exactly one split.

    Splitting happens ONLY at document/contract level.
    """

    ordered_documents = sorted(
        documents,
        key=lambda document: deterministic_key(
            document["document_id"]
        ),
    )

    train_count, validation_count, test_count = (
        calculate_split_counts(len(ordered_documents))
    )

    assignments: dict[str, str] = {}

    for index, document in enumerate(ordered_documents):
        document_id = document["document_id"]

        if index < train_count:
            split = "train"

        elif index < train_count + validation_count:
            split = "validation"

        else:
            split = "test"

        assignments[document_id] = split

    expected_total = (
        train_count
        + validation_count
        + test_count
    )

    if expected_total != len(ordered_documents):
        raise RuntimeError(
            "Split count calculation does not equal "
            "the total document count."
        )

    return assignments


def group_records_by_split(
    data: dict[str, Any],
    assignments: dict[str, str],
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """
    Place every benchmark record into the split belonging
    to its document.

    This prevents questions, answers, citations, risks,
    and clause spans from crossing document boundaries.
    """

    result = {
        "train": {
            "documents": [],
            "clause_spans": [],
            "questions": [],
            "ground_truth_answers": [],
            "citations": [],
            "risks": [],
        },
        "validation": {
            "documents": [],
            "clause_spans": [],
            "questions": [],
            "ground_truth_answers": [],
            "citations": [],
            "risks": [],
        },
        "test": {
            "documents": [],
            "clause_spans": [],
            "questions": [],
            "ground_truth_answers": [],
            "citations": [],
            "risks": [],
        },
    }

    # ---------------------------------------------------------
    # DOCUMENTS
    # ---------------------------------------------------------

    for document in data["documents"]:
        document_id = document.get("document_id")

        split = assignments.get(document_id)

        if split is None:
            raise RuntimeError(
                f"Document has no split assignment: {document_id}"
            )

        result[split]["documents"].append(document)

    # ---------------------------------------------------------
    # CLAUSE SPANS
    # ---------------------------------------------------------

    for clause_span in data["clause_spans"]:
        document_id = clause_span.get("document_id")

        split = assignments.get(document_id)

        if split is None:
            raise RuntimeError(
                "Clause span references an unknown document: "
                f"{document_id}"
            )

        result[split]["clause_spans"].append(
            clause_span
        )

    # ---------------------------------------------------------
    # QUESTIONS
    # ---------------------------------------------------------

    for question in data["questions"]:
        document_id = question.get("document_id")

        split = assignments.get(document_id)

        if split is None:
            raise RuntimeError(
                "Question references an unknown document: "
                f"{document_id}"
            )

        result[split]["questions"].append(question)

    # ---------------------------------------------------------
    # GROUND TRUTH ANSWERS
    # ---------------------------------------------------------

    for answer in data["ground_truth_answers"]:
        document_id = answer.get("document_id")

        split = assignments.get(document_id)

        if split is None:
            raise RuntimeError(
                "Ground truth answer references an unknown "
                f"document: {document_id}"
            )

        result[split]["ground_truth_answers"].append(
            answer
        )

    # ---------------------------------------------------------
    # CITATIONS
    # ---------------------------------------------------------

    for citation in data["citations"]:
        document_id = citation.get("document_id")

        split = assignments.get(document_id)

        if split is None:
            raise RuntimeError(
                "Citation references an unknown document: "
                f"{document_id}"
            )

        result[split]["citations"].append(
            citation
        )

    # ---------------------------------------------------------
    # RISKS
    # ---------------------------------------------------------

    for risk in data["risks"]:
        document_id = risk.get("document_id")

        split = assignments.get(document_id)

        if split is None:
            raise RuntimeError(
                "Risk record references an unknown document: "
                f"{document_id}"
            )

        result[split]["risks"].append(risk)

    return result


def validate_no_document_overlap(
    assignments: dict[str, str],
) -> None:
    split_documents = {
        "train": {
            document_id
            for document_id, split in assignments.items()
            if split == "train"
        },
        "validation": {
            document_id
            for document_id, split in assignments.items()
            if split == "validation"
        },
        "test": {
            document_id
            for document_id, split in assignments.items()
            if split == "test"
        },
    }

    train_validation_overlap = (
        split_documents["train"]
        & split_documents["validation"]
    )

    train_test_overlap = (
        split_documents["train"]
        & split_documents["test"]
    )

    validation_test_overlap = (
        split_documents["validation"]
        & split_documents["test"]
    )

    if train_validation_overlap:
        raise RuntimeError(
            "Document leakage detected between train "
            "and validation."
        )

    if train_test_overlap:
        raise RuntimeError(
            "Document leakage detected between train "
            "and test."
        )

    if validation_test_overlap:
        raise RuntimeError(
            "Document leakage detected between validation "
            "and test."
        )


def validate_record_document_consistency(
    splits: dict[str, dict[str, list[dict[str, Any]]]],
) -> None:
    """
    Ensure every record belongs to a document present in
    the same split.
    """

    for split_name, split_data in splits.items():

        document_ids = {
            document["document_id"]
            for document in split_data["documents"]
        }

        for field in (
            "clause_spans",
            "questions",
            "ground_truth_answers",
            "citations",
            "risks",
        ):
            for record in split_data[field]:
                document_id = record.get("document_id")

                if document_id not in document_ids:
                    raise RuntimeError(
                        f"Split integrity failure: {field} record "
                        f"references document {document_id}, "
                        f"which is not in {split_name}."
                    )


def validate_global_counts(
    original: dict[str, Any],
    splits: dict[str, dict[str, list[dict[str, Any]]]],
) -> None:
    fields = [
        "documents",
        "clause_spans",
        "questions",
        "ground_truth_answers",
        "citations",
        "risks",
    ]

    for field in fields:
        original_count = len(original[field])

        split_count = sum(
            len(splits[split][field])
            for split in (
                "train",
                "validation",
                "test",
            )
        )

        if original_count != split_count:
            raise RuntimeError(
                f"Global count mismatch for {field}: "
                f"original={original_count}, "
                f"splits={split_count}"
            )


def validate_split_counts(
    splits: dict[str, dict[str, list[dict[str, Any]]]],
) -> None:
    total_documents = sum(
        len(splits[split]["documents"])
        for split in (
            "train",
            "validation",
            "test",
        )
    )

    train_count, validation_count, test_count = (
        calculate_split_counts(total_documents)
    )

    expected = {
        "train": train_count,
        "validation": validation_count,
        "test": test_count,
    }

    for split, expected_count in expected.items():
        actual_count = len(
            splits[split]["documents"]
        )

        if actual_count != expected_count:
            raise RuntimeError(
                f"{split} document count mismatch: "
                f"expected={expected_count}, "
                f"actual={actual_count}"
            )


def build_output(
    data: dict[str, Any],
    assignments: dict[str, str],
    splits: dict[str, dict[str, list[dict[str, Any]]]],
) -> dict[str, Any]:

    statistics: dict[str, Any] = {}

    for split in (
        "train",
        "validation",
        "test",
    ):
        split_data = splits[split]

        statistics[split] = {
            "documents": len(
                split_data["documents"]
            ),
            "clause_spans": len(
                split_data["clause_spans"]
            ),
            "questions": len(
                split_data["questions"]
            ),
            "ground_truth_answers": len(
                split_data["ground_truth_answers"]
            ),
            "citations": len(
                split_data["citations"]
            ),
            "risks": len(
                split_data["risks"]
            ),
        }

    document_assignments = [
        {
            "document_id": document_id,
            "split": split,
        }
        for document_id, split in sorted(
            assignments.items()
        )
    ]

    return {
        "schema_version": data.get(
            "schema_version"
        ),
        "split_version": SPLIT_VERSION,
        "benchmark": data.get(
            "benchmark",
            "EGLR-Bench",
        ),
        "source": {
            "dataset": "CUAD",
            "input_file": str(
                DEFAULT_INPUT
            ),
            "random_seed": RANDOM_SEED,
        },
        "split_policy": {
            "unit": "contract",
            "train_ratio": TRAIN_RATIO,
            "validation_ratio": VALIDATION_RATIO,
            "test_ratio": TEST_RATIO,
            "leakage_prevention": (
                "A contract and all records derived from that "
                "contract remain in exactly one split."
            ),
        },
        "statistics": statistics,
        "document_assignments": document_assignments,
        "splits": splits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create a deterministic contract-level "
            "train/validation/test split for EGLR-Bench."
        )
    )

    parser.add_argument(
        "input",
        nargs="?",
        default=str(DEFAULT_INPUT),
        help="Path to benchmark_schema.json",
    )

    parser.add_argument(
        "output",
        nargs="?",
        default=str(DEFAULT_OUTPUT),
        help="Path to benchmark_splits.json",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    print()
    print(f"Input: {input_path}")

    data = load_json(input_path)

    print(
        "Contracts loaded:",
        len(data.get("documents", [])),
    )

    print(
        "Questions loaded:",
        len(data.get("questions", [])),
    )

    print()

    validate_input(data)

    document_index = build_document_index(
        data["documents"]
    )

    assignments = assign_documents(
        list(document_index.values())
    )

    validate_no_document_overlap(
        assignments
    )

    splits = group_records_by_split(
        data,
        assignments,
    )

    validate_record_document_consistency(
        splits
    )

    validate_global_counts(
        data,
        splits,
    )

    validate_split_counts(
        splits
    )

    output = build_output(
        data,
        assignments,
        splits,
    )

    save_json(
        output,
        output_path,
    )

    train_documents = len(
        splits["train"]["documents"]
    )

    validation_documents = len(
        splits["validation"]["documents"]
    )

    test_documents = len(
        splits["test"]["documents"]
    )

    print("Benchmark split validation: PASS")
    print("Contract-level split validation: PASS")
    print("Document leakage validation: PASS")
    print("Record-to-document consistency: PASS")
    print("Global record count validation: PASS")
    print("Split count validation: PASS")

    print()
    print("BENCHMARK SPLIT SUMMARY")
    print("-----------------------")
    print("Split unit: Contract / Document")
    print("Random seed:", RANDOM_SEED)
    print()
    print("TRAIN")
    print("  Documents:", train_documents)
    print(
        "  Questions:",
        len(splits["train"]["questions"]),
    )
    print(
        "  Ground truth answers:",
        len(
            splits["train"][
                "ground_truth_answers"
            ]
        ),
    )

    print()
    print("VALIDATION")
    print("  Documents:", validation_documents)
    print(
        "  Questions:",
        len(
            splits["validation"]["questions"]
        ),
    )
    print(
        "  Ground truth answers:",
        len(
            splits["validation"][
                "ground_truth_answers"
            ]
        ),
    )

    print()
    print("TEST")
    print("  Documents:", test_documents)
    print(
        "  Questions:",
        len(splits["test"]["questions"]),
    )
    print(
        "  Ground truth answers:",
        len(
            splits["test"][
                "ground_truth_answers"
            ]
        ),
    )

    print()
    print("SPLIT RATIOS")
    print("------------")
    print("Train: 70%")
    print("Validation: 15%")
    print("Test: 15%")

    print()
    print("LEAKAGE POLICY")
    print("--------------")
    print(
        "All questions, clause spans, answers, citations, "
        "and risks belonging to a contract remain in "
        "the same split."
    )

    print()
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()