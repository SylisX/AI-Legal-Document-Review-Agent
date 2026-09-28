from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


DEFAULT_SCHEMA = Path("outputs/benchmark_schema.json")
DEFAULT_SPLITS = Path("outputs/benchmark_splits.json")
DEFAULT_OUTPUT = Path("outputs/adversarial_cases.json")

SCHEMA_VERSION = "eglrb-adversarial-v1"
BENCHMARK_NAME = "EGLR-Bench"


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


def stable_id(prefix: str, value: str) -> str:
    digest = hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()[:16]

    return f"{prefix}-{digest}"


def normalize_text(value: Any) -> str:
    if value is None:
        return ""

    return " ".join(str(value).split())


def validate_inputs(
    schema: dict[str, Any],
    splits: dict[str, Any],
) -> None:

    required_schema_fields = [
        "documents",
        "questions",
        "ground_truth_answers",
        "citations",
        "clause_spans",
    ]

    for field in required_schema_fields:
        if field not in schema:
            raise RuntimeError(
                f"Benchmark schema missing required field: {field}"
            )

    required_split_fields = [
        "document_assignments",
        "splits",
    ]

    for field in required_split_fields:
        if field not in splits:
            raise RuntimeError(
                f"Benchmark splits missing required field: {field}"
            )

    if not isinstance(schema["documents"], list):
        raise RuntimeError("schema.documents must be a list.")

    if not isinstance(schema["questions"], list):
        raise RuntimeError("schema.questions must be a list.")

    if not isinstance(schema["ground_truth_answers"], list):
        raise RuntimeError(
            "schema.ground_truth_answers must be a list."
        )

    if not isinstance(schema["citations"], list):
        raise RuntimeError("schema.citations must be a list.")

    if not isinstance(schema["clause_spans"], list):
        raise RuntimeError("schema.clause_spans must be a list.")


def build_split_index(
    splits: dict[str, Any],
) -> dict[str, str]:

    result: dict[str, str] = {}

    assignments = splits.get(
        "document_assignments",
        [],
    )

    if not isinstance(assignments, list):
        raise RuntimeError(
            "document_assignments must be a list."
        )

    for assignment in assignments:

        if not isinstance(assignment, dict):
            continue

        document_id = assignment.get(
            "document_id"
        )

        split = assignment.get("split")

        if not document_id or not split:
            raise RuntimeError(
                "Invalid document assignment."
            )

        if document_id in result:
            raise RuntimeError(
                f"Duplicate document assignment: {document_id}"
            )

        result[document_id] = split

    return result


def build_question_index(
    questions: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:

    result: dict[str, dict[str, Any]] = {}

    for question in questions:

        question_id = question.get(
            "question_id"
        )

        if not question_id:
            raise RuntimeError(
                "Question missing question_id."
            )

        if question_id in result:
            raise RuntimeError(
                f"Duplicate question_id: {question_id}"
            )

        result[question_id] = question

    return result


def build_answer_index(
    answers: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:

    result: dict[str, list[dict[str, Any]]] = {}

    for answer in answers:

        question_id = answer.get(
            "question_id"
        )

        if not question_id:
            continue

        result.setdefault(
            question_id,
            [],
        ).append(answer)

    return result


def build_document_question_groups(
    questions: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:

    result: dict[str, list[dict[str, Any]]] = {}

    for question in questions:

        document_id = question.get(
            "document_id"
        )

        if not document_id:
            continue

        result.setdefault(
            document_id,
            [],
        ).append(question)

    return result


def overlap(
    start_a: int,
    end_a: int,
    start_b: int,
    end_b: int,
) -> int:

    left = max(
        start_a,
        start_b,
    )

    right = min(
        end_a,
        end_b,
    )

    return max(
        0,
        right - left,
    )


def distance(
    start_a: int,
    end_a: int,
    start_b: int,
    end_b: int,
) -> int:

    if end_a < start_b:
        return start_b - end_a

    if end_b < start_a:
        return start_a - end_b

    return 0


def create_candidate_pair(
    first: dict[str, Any],
    second: dict[str, Any],
) -> dict[str, Any] | None:

    first_start = first.get("char_start")
    first_end = first.get("char_end")

    second_start = second.get("char_start")
    second_end = second.get("char_end")

    if not isinstance(first_start, int):
        return None

    if not isinstance(first_end, int):
        return None

    if not isinstance(second_start, int):
        return None

    if not isinstance(second_end, int):
        return None

    if first_end < first_start:
        return None

    if second_end < second_start:
        return None

    overlap_size = overlap(
        first_start,
        first_end,
        second_start,
        second_end,
    )

    separation = distance(
        first_start,
        first_end,
        second_start,
        second_end,
    )

    # A case is considered adversarial when two different
    # clause categories point to overlapping evidence or
    # evidence that is immediately adjacent.
    if overlap_size == 0 and separation > 80:
        return None

    if (
        first.get("clause_type")
        == second.get("clause_type")
    ):
        return None

    if first.get("question_id") == second.get(
        "question_id"
    ):
        return None

    return {
        "first": first,
        "second": second,
        "overlap_characters": overlap_size,
        "separation_characters": separation,
    }


def build_answer_records(
    schema: dict[str, Any],
) -> list[dict[str, Any]]:

    questions = schema["questions"]
    answers = schema["ground_truth_answers"]

    question_index = build_question_index(
        questions
    )

    answer_index = build_answer_index(
        answers
    )

    records: list[dict[str, Any]] = []

    for question_id, question_answers in answer_index.items():

        question = question_index.get(
            question_id
        )

        if question is None:
            continue

        clause_type = question.get(
            "question_type",
            "Unknown",
        )

        document_id = question.get(
            "document_id"
        )

        for answer in question_answers:

            char_start = answer.get(
                "char_start"
            )

            char_end = answer.get(
                "char_end"
            )

            if not isinstance(char_start, int):
                continue

            if not isinstance(char_end, int):
                continue

            if char_end < char_start:
                continue

            records.append(
                {
                    "document_id": document_id,
                    "question_id": question_id,
                    "clause_type": clause_type,
                    "question_text": question.get(
                        "question_text",
                        "",
                    ),
                    "answer_id": answer.get(
                        "answer_id"
                    ),
                    "answer_text": answer.get(
                        "text",
                        "",
                    ),
                    "char_start": char_start,
                    "char_end": char_end,
                }
            )

    return records


def build_adversarial_cases(
    schema: dict[str, Any],
    splits: dict[str, Any],
) -> dict[str, Any]:

    split_index = build_split_index(
        splits
    )

    records = build_answer_records(
        schema
    )

    test_records = [
        record
        for record in records
        if split_index.get(
            record["document_id"]
        ) == "test"
    ]

    document_groups: dict[
        str,
        list[dict[str, Any]]
    ] = {}

    for record in test_records:

        document_groups.setdefault(
            record["document_id"],
            [],
        ).append(record)

    cases: list[dict[str, Any]] = []

    seen_case_ids: set[str] = set()

    for document_id in sorted(
        document_groups
    ):

        document_records = document_groups[
            document_id
        ]

        document_records = sorted(
            document_records,
            key=lambda item: (
                item["char_start"],
                item["char_end"],
                item["question_id"],
            ),
        )

        for index, first in enumerate(
            document_records
        ):

            for second in document_records[
                index + 1:
            ]:

                candidate = create_candidate_pair(
                    first,
                    second,
                )

                if candidate is None:
                    continue

                first_record = candidate["first"]
                second_record = candidate["second"]

                if not first_record.get("answer_id"):
                    continue

                if not second_record.get("answer_id"):
                    continue

                start = min(
                    first_record["char_start"],
                    second_record["char_start"],
                )

                end = max(
                    first_record["char_end"],
                    second_record["char_end"],
                )

                case_seed = (
                    f"{document_id}|"
                    f"{first_record['question_id']}|"
                    f"{second_record['question_id']}|"
                    f"{start}|"
                    f"{end}"
                )

                case_id = stable_id(
                    "adv",
                    case_seed,
                )

                if case_id in seen_case_ids:
                    continue

                seen_case_ids.add(
                    case_id
                )

                cases.append(
                    {
                        "case_id": case_id,
                        "document_id": document_id,
                        "split_origin": "test",
                        "held_out": True,
                        "adversarial_type": (
                            "ambiguous_overlapping_evidence"
                            if candidate[
                                "overlap_characters"
                            ] > 0
                            else
                            "ambiguous_adjacent_evidence"
                        ),
                        "source": {
                            "dataset": "CUAD",
                            "question_ids": [
                                first_record[
                                    "question_id"
                                ],
                                second_record[
                                    "question_id"
                                ],
                            ],
                            "answer_ids": [
                                first_record[
                                    "answer_id"
                                ],
                                second_record[
                                    "answer_id"
                                ],
                            ],
                        },
                        "competing_interpretations": [
                            {
                                "answer_id": first_record[
                                    "answer_id"
                                ],
                                "clause_type": first_record[
                                    "clause_type"
                                ],
                                "question_id": first_record[
                                    "question_id"
                                ],
                                "question_text": first_record[
                                    "question_text"
                                ],
                                "answer_text": first_record[
                                    "answer_text"
                                ],
                                "char_start": first_record[
                                    "char_start"
                                ],
                                "char_end": first_record[
                                    "char_end"
                                ],
                            },
                            {
                                "answer_id": second_record[
                                    "answer_id"
                                ],
                                "clause_type": second_record[
                                    "clause_type"
                                ],
                                "question_id": second_record[
                                    "question_id"
                                ],
                                "question_text": second_record[
                                    "question_text"
                                ],
                                "answer_text": second_record[
                                    "answer_text"
                                ],
                                "char_start": second_record[
                                    "char_start"
                                ],
                                "char_end": second_record[
                                    "char_end"
                                ],
                            },
                        ],
                        "evidence_relation": {
                            "overlap_characters": candidate[
                                "overlap_characters"
                            ],
                            "separation_characters": candidate[
                                "separation_characters"
                            ],
                            "context_start": start,
                            "context_end": end,
                        },
                    }
                )

    cases.sort(
        key=lambda item: item["case_id"]
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "benchmark": BENCHMARK_NAME,
        "description": (
            "Held-out adversarial cases derived from CUAD "
            "test-contract evidence where distinct clause "
            "types share overlapping or immediately adjacent "
            "evidence."
        ),
        "source": {
            "dataset": "CUAD",
            "benchmark_schema": str(
                DEFAULT_SCHEMA
            ),
            "benchmark_splits": str(
                DEFAULT_SPLITS
            ),
            "source_split": "test",
        },
        "generation_policy": {
            "case_unit": "document_evidence_pair",
            "held_out": True,
            "source_documents": "test split only",
            "synthetic_text": False,
            "legal_text_preserved": True,
            "minimum_overlap_characters": 1,
            "maximum_adjacent_gap_characters": 80,
        },
        "statistics": {
            "source_test_documents": len(
                {
                    item["document_id"]
                    for item in test_records
                }
            ),
            "source_answer_records": len(
                test_records
            ),
            "adversarial_cases": len(
                cases
            ),
            "overlapping_cases": sum(
                1
                for case in cases
                if case[
                    "adversarial_type"
                ]
                == "ambiguous_overlapping_evidence"
            ),
            "adjacent_cases": sum(
                1
                for case in cases
                if case[
                    "adversarial_type"
                ]
                == "ambiguous_adjacent_evidence"
            ),
        },
        "cases": cases,
    }


def validate_output(
    output: dict[str, Any],
    splits: dict[str, Any],
) -> None:

    cases = output.get(
        "cases",
        [],
    )

    if not cases:
        raise RuntimeError(
            "No adversarial cases were generated."
        )

    case_ids = [
        case.get("case_id")
        for case in cases
    ]

    if any(not case_id for case_id in case_ids):
        raise RuntimeError(
            "Adversarial case ID validation failed."
        )

    if len(case_ids) != len(
        set(case_ids)
    ):
        raise RuntimeError(
            "Adversarial case ID uniqueness validation failed."
        )

    split_index = build_split_index(
        splits
    )

    for case in cases:

        document_id = case.get(
            "document_id"
        )

        if not document_id:
            raise RuntimeError(
                "Adversarial case missing document_id."
            )

        if split_index.get(
            document_id
        ) != "test":
            raise RuntimeError(
                "Adversarial case source document "
                "is not in the test split."
            )

        if case.get(
            "held_out"
        ) is not True:
            raise RuntimeError(
                "Adversarial case is not marked held_out."
            )

        interpretations = case.get(
            "competing_interpretations",
            [],
        )

        if len(interpretations) != 2:
            raise RuntimeError(
                "Each adversarial case must contain "
                "exactly two competing interpretations."
            )

        clause_types = {
            item.get("clause_type")
            for item in interpretations
        }

        if len(clause_types) != 2:
            raise RuntimeError(
                "Competing interpretations must have "
                "different clause types."
            )

        for interpretation in interpretations:

            if not interpretation.get(
                "question_id"
            ):
                raise RuntimeError(
                    "Interpretation missing question_id."
                )

            if not interpretation.get(
                "answer_id"
            ):
                raise RuntimeError(
                    "Interpretation missing answer_id."
                )

            if not isinstance(
                interpretation.get(
                    "char_start"
                ),
                int,
            ):
                raise RuntimeError(
                    "Interpretation missing char_start."
                )

            if not isinstance(
                interpretation.get(
                    "char_end"
                ),
                int,
            ):
                raise RuntimeError(
                    "Interpretation missing char_end."
                )

    print(
        "Adversarial case validation: PASS"
    )
    print(
        "Case ID validation: PASS"
    )
    print(
        "Case ID uniqueness: PASS"
    )
    print(
        "Held-out test-document validation: PASS"
    )
    print(
        "Competing interpretation validation: PASS"
    )
    print(
        "Evidence span validation: PASS"
    )


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Create held-out adversarial ambiguous-clause "
            "cases from the CUAD benchmark."
        )
    )

    parser.add_argument(
        "schema",
        nargs="?",
        default=str(DEFAULT_SCHEMA),
        help="Path to benchmark_schema.json",
    )

    parser.add_argument(
        "splits",
        nargs="?",
        default=str(DEFAULT_SPLITS),
        help="Path to benchmark_splits.json",
    )

    parser.add_argument(
        "output",
        nargs="?",
        default=str(DEFAULT_OUTPUT),
        help="Path to adversarial_cases.json",
    )

    args = parser.parse_args()

    schema_path = Path(
        args.schema
    )

    splits_path = Path(
        args.splits
    )

    output_path = Path(
        args.output
    )

    print()
    print(
        f"Benchmark schema: {schema_path}"
    )
    print(
        f"Benchmark splits: {splits_path}"
    )

    schema = load_json(
        schema_path
    )

    splits = load_json(
        splits_path
    )

    print(
        "Documents loaded:",
        len(
            schema.get(
                "documents",
                [],
            )
        ),
    )

    print(
        "Questions loaded:",
        len(
            schema.get(
                "questions",
                [],
            )
        ),
    )

    print(
        "Ground truth answers loaded:",
        len(
            schema.get(
                "ground_truth_answers",
                [],
            )
        ),
    )

    validate_inputs(
        schema,
        splits,
    )

    print()
    print(
        "Creating held-out adversarial cases..."
    )

    output = build_adversarial_cases(
        schema,
        splits,
    )

    validate_output(
        output,
        splits,
    )

    save_json(
        output,
        output_path,
    )

    stats = output[
        "statistics"
    ]

    print()
    print(
        "ADVERSARIAL CASE SUMMARY"
    )
    print(
        "------------------------"
    )
    print(
        "Benchmark:",
        output["benchmark"],
    )
    print(
        "Schema version:",
        output["schema_version"],
    )
    print(
        "Source test documents:",
        stats[
            "source_test_documents"
        ],
    )
    print(
        "Source answer records:",
        stats[
            "source_answer_records"
        ],
    )
    print(
        "Adversarial cases:",
        stats[
            "adversarial_cases"
        ],
    )
    print(
        "Overlapping cases:",
        stats[
            "overlapping_cases"
        ],
    )
    print(
        "Adjacent cases:",
        stats[
            "adjacent_cases"
        ],
    )

    print()
    print(
        "HELD-OUT POLICY"
    )
    print(
        "---------------"
    )
    print(
        "Source documents: TEST split only"
    )
    print(
        "Synthetic legal text: NO"
    )
    print(
        "Original CUAD evidence preserved: YES"
    )
    print(
        "Held out from normal benchmark records: YES"
    )

    print()
    print(
        f"Output: {output_path}"
    )


if __name__ == "__main__":
    main()