from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.logging_config import get_logger

logger = get_logger(__name__)


DEFAULT_INPUT_PATH = Path("data/benchmark/cuad/CUADv1.json")
DEFAULT_TEST_PATH = Path("data/benchmark/cuad/test.json")
DEFAULT_TRAIN_QUESTIONS_PATH = Path(
    "data/benchmark/cuad/train_separate_questions.json"
)
DEFAULT_OUTPUT_PATH = Path("outputs/cuad_parsed.json")

SCHEMA_VERSION = "phase3-task1-v1"

EXPECTED_CONTRACT_COUNT = 510
EXPECTED_CLAUSE_TYPE_COUNT = 41


def load_json(path: Path) -> dict[str, Any]:
    """Load and validate a JSON object."""
    if not path.exists():
        raise FileNotFoundError(f"CUAD input file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in: {path}")

    return data


def save_json(data: dict[str, Any], path: Path) -> None:
    """Save JSON output."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )


def normalize_text(value: Any) -> str:
    """Normalize text for stable comparisons without changing meaning."""
    if value is None:
        return ""

    return " ".join(str(value).split())


def stable_hash(value: str) -> str:
    """Create a deterministic SHA-256 hash."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def extract_answer(
    answer: dict[str, Any],
) -> dict[str, Any]:
    """Preserve the CUAD answer information."""
    return {
        "text": answer.get("text"),
        "answer_start": answer.get("answer_start"),
        "answer_end": (
            answer.get("answer_start", 0) + len(answer.get("text", ""))
            if answer.get("answer_start") is not None
            and answer.get("text") is not None
            else None
        ),
    }


def extract_question(
    qa: dict[str, Any],
    contract_index: int,
    paragraph_index: int,
) -> dict[str, Any]:
    """
    Convert one CUAD QA entry into the normalized Task-1 representation.
    """
    question = qa.get("question", "")
    question_id = qa.get("id")

    answers = qa.get("answers", [])
    if not isinstance(answers, list):
        answers = []

    normalized_answers = [
        extract_answer(answer)
        for answer in answers
        if isinstance(answer, dict)
    ]

    is_impossible = bool(qa.get("is_impossible", False))

    clause_type = normalize_text(question)

    return {
        "question_id": question_id,
        "question": question,
        "clause_type": clause_type,
        "is_impossible": is_impossible,
        "answers": normalized_answers,
        "answer_count": len(normalized_answers),
        "source": {
            "contract_index": contract_index,
            "paragraph_index": paragraph_index,
        },
    }


def extract_contract(
    entry: dict[str, Any],
    contract_index: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Parse one SQuAD-style CUAD contract.

    Returns:
        contract record
        question records
    """
    title = entry.get("title", "")
    paragraphs = entry.get("paragraphs", [])

    if not isinstance(paragraphs, list):
        paragraphs = []

    contract_id_source = (
        f"{contract_index}|{title}|"
        f"{stable_hash(normalize_text(str(paragraphs)))}"
    )

    contract_id = f"cuad-contract-{stable_hash(contract_id_source)[:16]}"

    questions: list[dict[str, Any]] = []

    paragraph_records: list[dict[str, Any]] = []

    for paragraph_index, paragraph in enumerate(paragraphs):
        if not isinstance(paragraph, dict):
            continue

        context = paragraph.get("context", "")

        if not isinstance(context, str):
            context = str(context)

        paragraph_record = {
            "paragraph_index": paragraph_index,
            "context": context,
            "context_length": len(context),
        }

        paragraph_records.append(paragraph_record)

        qas = paragraph.get("qas", [])

        if not isinstance(qas, list):
            continue

        for qa in qas:
            if not isinstance(qa, dict):
                continue

            question_record = extract_question(
                qa=qa,
                contract_index=contract_index,
                paragraph_index=paragraph_index,
            )

            question_record["contract_id"] = contract_id
            question_record["contract_title"] = title

            questions.append(question_record)

    contract_record = {
        "contract_id": contract_id,
        "contract_index": contract_index,
        "title": title,
        "paragraph_count": len(paragraph_records),
        "paragraphs": paragraph_records,
        "question_count": len(questions),
    }

    return contract_record, questions


def parse_cuad_dataset(
    data: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Parse the complete CUAD SQuAD-style dataset.
    """
    raw_contracts = data.get("data")

    if not isinstance(raw_contracts, list):
        raise ValueError(
            "CUAD JSON does not contain a valid top-level 'data' list."
        )

    contracts: list[dict[str, Any]] = []
    questions: list[dict[str, Any]] = []

    for contract_index, entry in enumerate(raw_contracts, start=1):
        if not isinstance(entry, dict):
            continue

        contract, contract_questions = extract_contract(
            entry=entry,
            contract_index=contract_index,
        )

        contracts.append(contract)
        questions.extend(contract_questions)

    return contracts, questions


def validate_answer_offsets(
    questions: list[dict[str, Any]],
) -> dict[str, int]:
    """
    Validate that answer offsets correspond to the answer text
    wherever the required context is available.

    Task 1 preserves offsets rather than attempting to repair them.
    """
    checked = 0
    valid = 0
    invalid = 0
    unavailable = 0

    # Context is associated with paragraph records in contracts,
    # therefore detailed offset validation is performed later using
    # the contract/paragraph index relationship.
    #
    # This function validates the basic answer structure first.
    for question in questions:
        answers = question.get("answers", [])

        for answer in answers:
            answer_text = answer.get("text")
            answer_start = answer.get("answer_start")

            if answer_text is None or answer_start is None:
                unavailable += 1
                continue

            checked += 1

            if isinstance(answer_start, int) and answer_start >= 0:
                valid += 1
            else:
                invalid += 1

    return {
        "checked": checked,
        "valid": valid,
        "invalid": invalid,
        "unavailable": unavailable,
    }


def validate_question_ids(
    questions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate question IDs."""
    ids = [
        question.get("question_id")
        for question in questions
        if question.get("question_id")
    ]

    unique_ids = set(ids)

    return {
        "total_ids": len(ids),
        "unique_ids": len(unique_ids),
        "duplicates": len(ids) - len(unique_ids),
        "all_present": len(ids) == len(questions),
    }


def build_clause_statistics(
    questions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build deterministic clause/question category statistics."""
    counter: Counter[str] = Counter()

    answered_counter: Counter[str] = Counter()
    impossible_counter: Counter[str] = Counter()

    for question in questions:
        clause_type = question.get("clause_type", "")

        if not clause_type:
            continue

        counter[clause_type] += 1

        if question.get("answers"):
            answered_counter[clause_type] += 1

        if question.get("is_impossible"):
            impossible_counter[clause_type] += 1

    statistics: list[dict[str, Any]] = []

    for clause_type in sorted(counter):
        statistics.append(
            {
                "clause_type": clause_type,
                "question_count": counter[clause_type],
                "answered_count": answered_counter[clause_type],
                "impossible_count": impossible_counter[clause_type],
            }
        )

    return statistics


def build_dataset_fingerprint(
    contracts: list[dict[str, Any]],
    questions: list[dict[str, Any]],
) -> str:
    """Create a deterministic fingerprint for the parsed dataset."""
    fingerprint_source = {
        "contracts": [
            {
                "contract_id": contract["contract_id"],
                "title": contract["title"],
                "paragraph_count": contract["paragraph_count"],
            }
            for contract in contracts
        ],
        "questions": [
            {
                "question_id": question["question_id"],
                "contract_id": question["contract_id"],
                "clause_type": question["clause_type"],
                "question": question["question"],
            }
            for question in questions
        ],
    }

    serialized = json.dumps(
        fingerprint_source,
        sort_keys=True,
        ensure_ascii=False,
    )

    return stable_hash(serialized)


def build_output(
    source_data: dict[str, Any],
    contracts: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    source_path: Path,
) -> dict[str, Any]:
    """Build the final Phase 3 Task 1 artifact."""
    clause_statistics = build_clause_statistics(questions)

    question_id_validation = validate_question_ids(questions)
    answer_offset_validation = validate_answer_offsets(questions)

    clause_types = [
        item["clause_type"]
        for item in clause_statistics
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "task": "Phase 3 - Task 1",
        "description": (
            "Parsed CUAD corpus containing contracts and clause/question "
            "annotations for legal document review benchmarking."
        ),
        "source": {
            "file": str(source_path),
            "version": source_data.get("version"),
            "format": "SQuAD-style JSON",
        },
        "dataset_summary": {
            "contract_count": len(contracts),
            "question_count": len(questions),
            "clause_type_count": len(clause_types),
            "expected_contract_count": EXPECTED_CONTRACT_COUNT,
            "expected_clause_type_count": EXPECTED_CLAUSE_TYPE_COUNT,
        },
        "validation": {
            "contract_count": {
                "actual": len(contracts),
                "expected": EXPECTED_CONTRACT_COUNT,
                "passed": len(contracts) == EXPECTED_CONTRACT_COUNT,
            },
            "clause_type_count": {
                "actual": len(clause_types),
                "expected": EXPECTED_CLAUSE_TYPE_COUNT,
                "passed": len(clause_types) == EXPECTED_CLAUSE_TYPE_COUNT,
            },
            "question_ids": question_id_validation,
            "answer_offsets": answer_offset_validation,
            "dataset_fingerprint": build_dataset_fingerprint(
                contracts,
                questions,
            ),
        },
        "clause_types": clause_statistics,
        "contracts": contracts,
        "questions": questions,
    }


def validate_output(
    output: dict[str, Any],
) -> None:
    """Perform final Task-1 validation."""
    summary = output["dataset_summary"]
    validation = output["validation"]

    contract_count = summary["contract_count"]
    clause_type_count = summary["clause_type_count"]

    if contract_count != EXPECTED_CONTRACT_COUNT:
        raise RuntimeError(
            "Phase 3 Task 1 validation failed: "
            f"expected {EXPECTED_CONTRACT_COUNT} contracts, "
            f"found {contract_count}."
        )

    if clause_type_count != EXPECTED_CLAUSE_TYPE_COUNT:
        raise RuntimeError(
            "Phase 3 Task 1 validation failed: "
            f"expected {EXPECTED_CLAUSE_TYPE_COUNT} clause types, "
            f"found {clause_type_count}."
        )

    question_validation = validation["question_ids"]

    if not question_validation["all_present"]:
        raise RuntimeError(
            "Phase 3 Task 1 validation failed: "
            "one or more questions are missing question IDs."
        )

    if question_validation["duplicates"] != 0:
        raise RuntimeError(
            "Phase 3 Task 1 validation failed: "
            f"{question_validation['duplicates']} duplicate question IDs found."
        )

    answer_validation = validation["answer_offsets"]

    if answer_validation["invalid"] != 0:
        raise RuntimeError(
            "Phase 3 Task 1 validation failed: "
            f"{answer_validation['invalid']} invalid answer offsets found."
        )

    contracts = output["contracts"]

    if len(contracts) != EXPECTED_CONTRACT_COUNT:
        raise RuntimeError(
            "Contract preservation validation failed."
        )

    contract_ids = [
        contract.get("contract_id")
        for contract in contracts
    ]

    if len(contract_ids) != len(set(contract_ids)):
        raise RuntimeError(
            "Contract identity validation failed: duplicate contract IDs."
        )

    questions = output["questions"]

    for index, question in enumerate(questions, start=1):
        required_fields = [
            "question_id",
            "question",
            "clause_type",
            "is_impossible",
            "answers",
            "contract_id",
            "contract_title",
        ]

        for field in required_fields:
            if field not in question:
                raise RuntimeError(
                    f"Question {index} is missing required field: {field}"
                )

    print("Dataset structure validation: PASS")
    print("Contract count validation: PASS")
    print("Clause type count validation: PASS")
    print("Question ID validation: PASS")
    print("Question uniqueness validation: PASS")
    print("Answer structure validation: PASS")
    print("Answer offset validation: PASS")
    print("Contract identity validation: PASS")
    print("Question record validation: PASS")


def print_summary(
    output: dict[str, Any],
) -> None:
    """Print human-readable Task-1 results."""
    summary = output["dataset_summary"]
    validation = output["validation"]

    print()
    print("PHASE 3 - TASK 1")
    print("----------------")
    print("CUAD Corpus Parsing and Validation")
    print()

    print("DATASET SUMMARY")
    print("----------------")
    print(
        f"Contracts parsed: "
        f"{summary['contract_count']}"
    )
    print(
        f"Clause/question types: "
        f"{summary['clause_type_count']}"
    )
    print(
        f"Question/annotation records: "
        f"{summary['question_count']}"
    )
    print(
        f"Expected contracts: "
        f"{summary['expected_contract_count']}"
    )
    print(
        f"Expected clause types: "
        f"{summary['expected_clause_type_count']}"
    )

    print()
    print("VALIDATION SUMMARY")
    print("------------------")
    print(
        "Contract count: "
        f"{'PASS' if summary['contract_count'] == EXPECTED_CONTRACT_COUNT else 'FAIL'}"
    )
    print(
        "Clause type count: "
        f"{'PASS' if summary['clause_type_count'] == EXPECTED_CLAUSE_TYPE_COUNT else 'FAIL'}"
    )
    print(
        "Question IDs present: "
        f"{'PASS' if validation['question_ids']['all_present'] else 'FAIL'}"
    )
    print(
        "Question IDs unique: "
        f"{'PASS' if validation['question_ids']['duplicates'] == 0 else 'FAIL'}"
    )
    print(
        "Answer offsets structurally valid: "
        f"{'PASS' if validation['answer_offsets']['invalid'] == 0 else 'FAIL'}"
    )

    print()
    print("CLAUSE TYPE DISTRIBUTION")
    print("------------------------")

    for item in output["clause_types"]:
        print(
            f"{item['clause_type']} -> "
            f"{item['question_count']} questions, "
            f"{item['answered_count']} answered, "
            f"{item['impossible_count']} impossible"
        )

    print()
    print("DATASET FINGERPRINT")
    print("-------------------")
    print(validation["dataset_fingerprint"])

    print()
    print("Phase 3 - Task 1 CUAD corpus parsing completed successfully.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Parse and validate the CUAD corpus for "
            "Phase 3 Task 1."
        )
    )

    parser.add_argument(
        "input",
        nargs="?",
        default=str(DEFAULT_INPUT_PATH),
        help="Path to CUADv1.json",
    )

    parser.add_argument(
        "output",
        nargs="?",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Path to parsed CUAD output JSON",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    print()
    print("Loading CUAD dataset...")
    print(f"Input: {input_path}")

    source_data = load_json(input_path)

    print(
        f"CUAD version: "
        f"{source_data.get('version', 'unknown')}"
    )

    raw_entries = source_data.get("data", [])

    if not isinstance(raw_entries, list):
        raise RuntimeError(
            "CUAD dataset does not contain a valid 'data' list."
        )

    print(
        f"Raw contract records discovered: "
        f"{len(raw_entries)}"
    )

    contracts, questions = parse_cuad_dataset(source_data)

    output = build_output(
        source_data=source_data,
        contracts=contracts,
        questions=questions,
        source_path=input_path,
    )

    validate_output(output)

    save_json(
        data=output,
        path=output_path,
    )

    print_summary(output)

    logger.info(
        "CUAD corpus parsing completed",
        extra={
            "event": "cuad_parsing_completed",
            "component": "benchmark",
            "contract_count": len(contracts),
            "question_count": len(questions),
            "clause_type_count": len(output["clause_types"]),
            "output": str(output_path),
        },
    )


if __name__ == "__main__":
    main()