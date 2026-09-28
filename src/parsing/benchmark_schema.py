from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


DEFAULT_INPUT = Path("outputs/cuad_parsed.json")
DEFAULT_OUTPUT = Path("outputs/benchmark_schema.json")

SCHEMA_VERSION = "eglrb-benchmark-v1"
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


def validate_input_structure(
    data: dict[str, Any],
) -> None:
    required = [
        "clause_types",
        "contracts",
        "questions",
    ]

    for field in required:
        if field not in data:
            raise RuntimeError(
                f"CUAD parsed input is missing required field: {field}"
            )

    if not isinstance(data["clause_types"], list):
        raise RuntimeError(
            "clause_types must be a list."
        )

    if not isinstance(data["contracts"], list):
        raise RuntimeError(
            "contracts must be a list."
        )

    if not isinstance(data["questions"], list):
        raise RuntimeError(
            "questions must be a list."
        )


def build_contract_index(
    contracts: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}

    for contract in contracts:
        contract_id = contract.get("contract_id")

        if not contract_id:
            raise RuntimeError(
                "Contract missing contract_id."
            )

        if contract_id in index:
            raise RuntimeError(
                f"Duplicate contract_id detected: {contract_id}"
            )

        index[contract_id] = contract

    return index


def build_question_index(
    questions: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}

    for question in questions:
        question_id = question.get("question_id")

        if not question_id:
            raise RuntimeError(
                "Question missing question_id."
            )

        if question_id in index:
            raise RuntimeError(
                f"Duplicate question_id detected: {question_id}"
            )

        index[question_id] = question

    return index


def extract_question_contract_id(
    question: dict[str, Any],
) -> str | None:
    for key in (
        "contract_id",
        "document_id",
        "contract",
    ):
        value = question.get(key)

        if isinstance(value, str) and value:
            return value

    return None


def extract_question_type(
    question: dict[str, Any],
) -> str:
    for key in (
        "clause_type",
        "question_type",
        "category",
        "type",
    ):
        value = question.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return "Unknown"


def extract_question_text(
    question: dict[str, Any],
) -> str:
    for key in (
        "question",
        "question_text",
        "text",
    ):
        value = question.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


def extract_answers(
    question: dict[str, Any],
) -> list[dict[str, Any]]:
    answers = question.get("answers", [])

    if not isinstance(answers, list):
        return []

    result: list[dict[str, Any]] = []

    for answer_index, answer in enumerate(answers):
        if not isinstance(answer, dict):
            continue

        text = answer.get("text", "")

        if text is None:
            text = ""

        answer_start = answer.get("answer_start")

        result.append(
            {
                "answer_index": answer_index,
                "text": str(text),
                "answer_start": answer_start,
            }
        )

    return result


def build_paragraph_index(
    contract: dict[str, Any],
) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}

    paragraphs = contract.get("paragraphs", [])

    if not isinstance(paragraphs, list):
        return result

    for paragraph in paragraphs:
        if not isinstance(paragraph, dict):
            continue

        index = paragraph.get("paragraph_index")

        if isinstance(index, int):
            result[index] = paragraph

    return result


def create_citation(
    document_id: str,
    clause_span_id: str,
    answer: dict[str, Any],
    paragraph_index: int | None,
) -> dict[str, Any]:

    citation_seed = (
        f"{document_id}|"
        f"{clause_span_id}|"
        f"{answer.get('answer_index')}|"
        f"{answer.get('answer_start')}|"
        f"{answer.get('text')}"
    )

    citation_id = stable_id(
        "citation",
        citation_seed,
    )

    answer_start = answer.get("answer_start")
    answer_text = answer.get("text", "")

    answer_end = (
        answer_start + len(answer_text)
        if isinstance(answer_start, int)
        else None
    )

    return {
        "citation_id": citation_id,
        "document_id": document_id,
        "clause_span_id": clause_span_id,
        "answer_index": answer.get("answer_index"),
        "paragraph_index": paragraph_index,
        "char_start": answer_start,
        "char_end": answer_end,
        "text": answer_text,
        "citation_status": (
            "valid"
            if isinstance(answer_start, int)
            else "unlocated"
        ),
    }


def create_risk_record(
    document_id: str,
    question_id: str,
    clause_span_id: str,
    clause_type: str,
    question: str,
) -> dict[str, Any]:
    """
    Create a deterministic risk record uniquely tied to
    one document/question/clause instance.

    The same CUAD clause type and question can occur in
    many different contracts, so the document ID,
    question ID and clause span ID are included in the
    risk identity to prevent collisions.
    """

    risk_seed = (
        f"{document_id}|"
        f"{question_id}|"
        f"{clause_span_id}|"
        f"{clause_type}|"
        f"{question}"
    )

    risk_id = stable_id(
        "risk",
        risk_seed,
    )

    return {
        "risk_id": risk_id,
        "document_id": document_id,
        "question_id": question_id,
        "clause_span_id": clause_span_id,
        "clause_type": clause_type,
        "risk_level": "not_assessed",
        "risk_score": None,
        "risk_reason": None,
        "support_label": "not_annotated",
        "human_review_required": True,
    }


def build_benchmark(
    data: dict[str, Any],
) -> dict[str, Any]:

    validate_input_structure(data)

    contracts = data["contracts"]
    questions = data["questions"]
    clause_types = data["clause_types"]

    contract_index = build_contract_index(
        contracts
    )

    question_index = build_question_index(
        questions
    )

    documents: list[dict[str, Any]] = []
    clause_spans: list[dict[str, Any]] = []
    benchmark_questions: list[dict[str, Any]] = []
    ground_truth_answers: list[dict[str, Any]] = []
    citations: list[dict[str, Any]] = []
    risks: list[dict[str, Any]] = []

    answered_count = 0
    unanswered_count = 0
    valid_evidence_count = 0
    invalid_evidence_count = 0

    seen_clause_span_ids: set[str] = set()

    # ---------------------------------------------------------
    # DOCUMENTS
    # ---------------------------------------------------------

    for contract in contracts:

        document_id = contract["contract_id"]

        documents.append(
            {
                "document_id": document_id,
                "document_index": contract.get(
                    "contract_index"
                ),
                "title": contract.get("title"),
                "paragraph_count": contract.get(
                    "paragraph_count"
                ),
                "source_dataset": "CUAD",
                "source_schema": data.get(
                    "schema_version"
                ),
            }
        )

    # ---------------------------------------------------------
    # QUESTIONS / CLAUSE SPANS / ANSWERS
    # ---------------------------------------------------------

    for question in questions:

        question_id = question["question_id"]

        contract_id = extract_question_contract_id(
            question
        )

        if not contract_id:

            contract_index_value = question.get(
                "contract_index"
            )

            if isinstance(
                contract_index_value,
                int,
            ):

                for contract in contracts:

                    if (
                        contract.get("contract_index")
                        == contract_index_value
                    ):

                        contract_id = contract.get(
                            "contract_id"
                        )

                        break

        if not contract_id:
            raise RuntimeError(
                f"Question {question_id} cannot be linked "
                "to a contract."
            )

        if contract_id not in contract_index:
            raise RuntimeError(
                f"Question {question_id} references "
                f"unknown contract: {contract_id}"
            )

        clause_type = extract_question_type(
            question
        )

        question_text = extract_question_text(
            question
        )

        answers = extract_answers(
            question
        )

        document = contract_index[
            contract_id
        ]

        paragraph_index_map = build_paragraph_index(
            document
        )

        # -----------------------------------------------------
        # CLAUSE SPAN
        # -----------------------------------------------------

        clause_span_seed = (
            f"{contract_id}|"
            f"{clause_type}|"
            f"{question_id}"
        )

        clause_span_id = stable_id(
            "clause",
            clause_span_seed,
        )

        if clause_span_id in seen_clause_span_ids:
            raise RuntimeError(
                f"Duplicate clause_span_id: "
                f"{clause_span_id}"
            )

        seen_clause_span_ids.add(
            clause_span_id
        )

        clause_spans.append(
            {
                "clause_span_id": clause_span_id,
                "document_id": contract_id,
                "clause_type": clause_type,
                "question_id": question_id,
                "span_source": "CUAD",
                "span_status": (
                    "has_answer"
                    if answers
                    else "no_answer"
                ),
            }
        )

        # -----------------------------------------------------
        # QUESTION
        # -----------------------------------------------------

        benchmark_questions.append(
            {
                "question_id": question_id,
                "document_id": contract_id,
                "clause_span_id": clause_span_id,
                "question_type": clause_type,
                "question_text": question_text,
                "source": "CUAD",
            }
        )

        if answers:
            answered_count += 1
        else:
            unanswered_count += 1

        # -----------------------------------------------------
        # GROUND TRUTH ANSWERS
        # -----------------------------------------------------

        for answer in answers:

            answer_text = answer.get(
                "text",
                "",
            )

            answer_start = answer.get(
                "answer_start"
            )

            answer_id = stable_id(
                "answer",
                (
                    f"{question_id}|"
                    f"{answer.get('answer_index')}|"
                    f"{answer_start}|"
                    f"{answer_text}"
                ),
            )

            answer_end = None

            if isinstance(
                answer_start,
                int,
            ):

                answer_end = (
                    answer_start
                    + len(answer_text)
                )

                if (
                    answer_start >= 0
                    and answer_end >= answer_start
                ):

                    valid_evidence_count += 1
                    answer_status = "valid"

                else:

                    invalid_evidence_count += 1
                    answer_status = "invalid"

            else:

                invalid_evidence_count += 1
                answer_status = "invalid"

            # -------------------------------------------------
            # PARAGRAPH LOCATION
            # -------------------------------------------------

            paragraph_index = None

            if isinstance(
                answer_start,
                int,
            ):

                paragraphs = document.get(
                    "paragraphs",
                    [],
                )

                for paragraph in paragraphs:

                    paragraph_context = paragraph.get(
                        "context",
                        "",
                    )

                    if not isinstance(
                        paragraph_context,
                        str,
                    ):
                        continue

                    if (
                        answer_text
                        and answer_text
                        in paragraph_context
                    ):

                        paragraph_index = (
                            paragraph.get(
                                "paragraph_index"
                            )
                        )

                        break

                # Conservative fallback:
                # preserve the offset without inventing
                # an exact paragraph when text matching fails.
                if paragraph_index is None:

                    for (
                        index,
                        paragraph,
                    ) in paragraph_index_map.items():

                        paragraph_context = (
                            paragraph.get(
                                "context",
                                "",
                            )
                        )

                        if (
                            isinstance(
                                paragraph_context,
                                str,
                            )
                            and answer_start
                            < len(paragraph_context)
                        ):

                            paragraph_index = index

                            break

            ground_truth_answers.append(
                {
                    "answer_id": answer_id,
                    "question_id": question_id,
                    "document_id": contract_id,
                    "clause_span_id": clause_span_id,
                    "text": answer_text,
                    "char_start": answer_start,
                    "char_end": answer_end,
                    "paragraph_index": paragraph_index,
                    "answer_status": answer_status,
                    "source": "CUAD",
                }
            )

            # -------------------------------------------------
            # CITATION
            # -------------------------------------------------

            citation = create_citation(
                document_id=contract_id,
                clause_span_id=clause_span_id,
                answer=answer,
                paragraph_index=paragraph_index,
            )

            citations.append(
                citation
            )

        # -----------------------------------------------------
        # RISK
        # -----------------------------------------------------

        risks.append(
            create_risk_record(
                document_id=contract_id,
                question_id=question_id,
                clause_span_id=clause_span_id,
                clause_type=clause_type,
                question=question_text,
            )
        )

    # ---------------------------------------------------------
    # OUTPUT
    # ---------------------------------------------------------

    return {
        "schema_version": SCHEMA_VERSION,
        "benchmark": BENCHMARK_NAME,
        "description": (
            "Unified benchmark representation for "
            "evidence-grounded legal document review "
            "using CUAD annotations."
        ),
        "source": {
            "dataset": "CUAD",
            "input_file": str(
                DEFAULT_INPUT
            ),
            "cuad_version": data.get(
                "source",
                {},
            ).get(
                "version",
                data.get(
                    "schema_version"
                ),
            ),
        },
        "statistics": {
            "contracts": len(documents),
            "question_records": len(
                benchmark_questions
            ),
            "clause_spans": len(
                clause_spans
            ),
            "ground_truth_answers": len(
                ground_truth_answers
            ),
            "answered_questions": answered_count,
            "unanswered_questions": unanswered_count,
            "valid_evidence_spans": (
                valid_evidence_count
            ),
            "invalid_evidence_spans": (
                invalid_evidence_count
            ),
            "citations": len(citations),
            "risk_records": len(risks),
            "clause_types": len(clause_types),
        },
        "documents": documents,
        "clause_spans": clause_spans,
        "questions": benchmark_questions,
        "ground_truth_answers": ground_truth_answers,
        "citations": citations,
        "risks": risks,
        "clause_types": clause_types,
    }


def validate_output(
    output: dict[str, Any],
) -> None:

    documents = output.get(
        "documents",
        [],
    )

    clause_spans = output.get(
        "clause_spans",
        [],
    )

    questions = output.get(
        "questions",
        [],
    )

    answers = output.get(
        "ground_truth_answers",
        [],
    )

    citations = output.get(
        "citations",
        [],
    )

    risks = output.get(
        "risks",
        [],
    )

    # ---------------------------------------------------------
    # BASIC VALIDATION
    # ---------------------------------------------------------

    if not documents:
        raise RuntimeError(
            "Benchmark schema validation failed: "
            "zero documents produced."
        )

    if not questions:
        raise RuntimeError(
            "Benchmark schema validation failed: "
            "zero questions produced."
        )

    if len(documents) != 510:
        raise RuntimeError(
            f"Expected 510 documents, "
            f"got {len(documents)}."
        )

    if len(questions) != 20910:
        raise RuntimeError(
            f"Expected 20910 questions, "
            f"got {len(questions)}."
        )

    # ---------------------------------------------------------
    # DOCUMENT IDS
    # ---------------------------------------------------------

    document_ids = [
        item.get("document_id")
        for item in documents
    ]

    if any(
        not value
        for value in document_ids
    ):
        raise RuntimeError(
            "Document ID validation failed."
        )

    if len(document_ids) != len(
        set(document_ids)
    ):
        raise RuntimeError(
            "Document ID uniqueness validation failed."
        )

    # ---------------------------------------------------------
    # QUESTION IDS
    # ---------------------------------------------------------

    question_ids = [
        item.get("question_id")
        for item in questions
    ]

    if any(
        not value
        for value in question_ids
    ):
        raise RuntimeError(
            "Question ID validation failed."
        )

    if len(question_ids) != len(
        set(question_ids)
    ):
        raise RuntimeError(
            "Question ID uniqueness validation failed."
        )

    # ---------------------------------------------------------
    # CLAUSE SPAN IDS
    # ---------------------------------------------------------

    clause_span_ids = [
        item.get("clause_span_id")
        for item in clause_spans
    ]

    if any(
        not value
        for value in clause_span_ids
    ):
        raise RuntimeError(
            "Clause span ID validation failed."
        )

    if len(clause_span_ids) != len(
        set(clause_span_ids)
    ):
        raise RuntimeError(
            "Clause span ID uniqueness validation failed."
        )

    # ---------------------------------------------------------
    # ANSWER IDS
    # ---------------------------------------------------------

    answer_ids = [
        item.get("answer_id")
        for item in answers
    ]

    if any(
        not value
        for value in answer_ids
    ):
        raise RuntimeError(
            "Ground truth answer ID validation failed."
        )

    if len(answer_ids) != len(
        set(answer_ids)
    ):
        raise RuntimeError(
            "Ground truth answer ID uniqueness validation failed."
        )

    # ---------------------------------------------------------
    # CITATION IDS
    # ---------------------------------------------------------

    citation_ids = [
        item.get("citation_id")
        for item in citations
    ]

    if any(
        not value
        for value in citation_ids
    ):
        raise RuntimeError(
            "Citation ID validation failed."
        )

    if len(citation_ids) != len(
        set(citation_ids)
    ):
        raise RuntimeError(
            "Citation ID uniqueness validation failed."
        )

    # ---------------------------------------------------------
    # RISK IDS
    # ---------------------------------------------------------

    risk_ids = [
        item.get("risk_id")
        for item in risks
    ]

    if any(
        not value
        for value in risk_ids
    ):
        raise RuntimeError(
            "Risk ID validation failed."
        )

    if len(risk_ids) != len(
        set(risk_ids)
    ):
        raise RuntimeError(
            "Risk ID uniqueness validation failed."
        )

    # ---------------------------------------------------------
    # QUESTION RELATIONSHIPS
    # ---------------------------------------------------------

    document_id_set = set(
        document_ids
    )

    clause_span_id_set = set(
        clause_span_ids
    )

    for question in questions:

        if not question.get(
            "document_id"
        ):
            raise RuntimeError(
                "Question missing document_id."
            )

        if question.get(
            "document_id"
        ) not in document_id_set:
            raise RuntimeError(
                "Question references unknown document."
            )

        if not question.get(
            "clause_span_id"
        ):
            raise RuntimeError(
                "Question missing clause_span_id."
            )

        if question.get(
            "clause_span_id"
        ) not in clause_span_id_set:
            raise RuntimeError(
                "Question references unknown clause span."
            )

    # ---------------------------------------------------------
    # ANSWER VALIDATION
    # ---------------------------------------------------------

    question_id_set = set(
        question_ids
    )

    for answer in answers:

        if not answer.get(
            "question_id"
        ):
            raise RuntimeError(
                "Ground truth answer missing question_id."
            )

        if answer.get(
            "question_id"
        ) not in question_id_set:
            raise RuntimeError(
                "Ground truth answer references "
                "unknown question."
            )

        if answer.get(
            "answer_status"
        ) == "valid":

            if not isinstance(
                answer.get("char_start"),
                int,
            ):
                raise RuntimeError(
                    "Valid answer has no character start."
                )

            if not isinstance(
                answer.get("char_end"),
                int,
            ):
                raise RuntimeError(
                    "Valid answer has no character end."
                )

            if (
                answer["char_end"]
                < answer["char_start"]
            ):
                raise RuntimeError(
                    "Invalid answer character span."
                )

    # ---------------------------------------------------------
    # RISK FIELD VALIDATION
    # ---------------------------------------------------------

    for risk in risks:

        if not risk.get("risk_id"):
            raise RuntimeError(
                "Risk record missing risk_id."
            )

        if not risk.get("document_id"):
            raise RuntimeError(
                "Risk record missing document_id."
            )

        if not risk.get("question_id"):
            raise RuntimeError(
                "Risk record missing question_id."
            )

        if not risk.get("clause_span_id"):
            raise RuntimeError(
                "Risk record missing clause_span_id."
            )

        if "support_label" not in risk:
            raise RuntimeError(
                "Risk record missing support_label."
            )

    # ---------------------------------------------------------
    # STATISTICS
    # ---------------------------------------------------------

    statistics = output.get(
        "statistics",
        {},
    )

    if statistics.get(
        "contracts"
    ) != len(documents):
        raise RuntimeError(
            "Statistics consistency failed "
            "for contracts."
        )

    if statistics.get(
        "question_records"
    ) != len(questions):
        raise RuntimeError(
            "Statistics consistency failed "
            "for questions."
        )

    if statistics.get(
        "clause_spans"
    ) != len(clause_spans):
        raise RuntimeError(
            "Statistics consistency failed "
            "for clause spans."
        )

    if statistics.get(
        "ground_truth_answers"
    ) != len(answers):
        raise RuntimeError(
            "Statistics consistency failed "
            "for answers."
        )

    if statistics.get(
        "citations"
    ) != len(citations):
        raise RuntimeError(
            "Statistics consistency failed "
            "for citations."
        )

    if statistics.get(
        "risk_records"
    ) != len(risks):
        raise RuntimeError(
            "Statistics consistency failed "
            "for risk records."
        )

    if (
        statistics.get("answered_questions")
        + statistics.get("unanswered_questions")
        != len(questions)
    ):
        raise RuntimeError(
            "Statistics consistency failed "
            "for answered/unanswered questions."
        )

    # ---------------------------------------------------------
    # VALIDATION OUTPUT
    # ---------------------------------------------------------

    print(
        "Benchmark schema validation: PASS"
    )

    print(
        "Document ID validation: PASS"
    )

    print(
        "Clause span validation: PASS"
    )

    print(
        "Question validation: PASS"
    )

    print(
        "Ground truth answer validation: PASS"
    )

    print(
        "Citation validation: PASS"
    )

    print(
        "Risk-field validation: PASS"
    )

    print(
        "Support-label field validation: PASS"
    )

    print(
        "Document ID uniqueness: PASS"
    )

    print(
        "Question ID uniqueness: PASS"
    )

    print(
        "Clause span ID uniqueness: PASS"
    )

    print(
        "Statistics consistency: PASS"
    )


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Convert parsed CUAD data into the "
            "unified EGLR benchmark schema."
        )
    )

    parser.add_argument(
        "input",
        nargs="?",
        default=str(DEFAULT_INPUT),
        help="Path to cuad_parsed.json",
    )

    parser.add_argument(
        "output",
        nargs="?",
        default=str(DEFAULT_OUTPUT),
        help="Path to benchmark_schema.json",
    )

    args = parser.parse_args()

    input_path = Path(
        args.input
    )

    output_path = Path(
        args.output
    )

    print()

    print(
        f"Input: {input_path}"
    )

    data = load_json(
        input_path
    )

    print(
        "CUAD version:",
        data.get(
            "source",
            {},
        ).get(
            "version",
            data.get(
                "schema_version",
                "unknown",
            ),
        ),
    )

    print(
        "Contracts loaded:",
        len(
            data.get(
                "contracts",
                [],
            )
        ),
    )

    print(
        "Questions loaded:",
        len(
            data.get(
                "questions",
                [],
            )
        ),
    )

    print()

    output = build_benchmark(
        data
    )

    validate_output(
        output
    )

    save_json(
        output,
        output_path
    )

    stats = output[
        "statistics"
    ]

    print()

    print(
        "BENCHMARK SCHEMA SUMMARY"
    )

    print(
        "-------------------------"
    )

    print(
        f"Benchmark: "
        f"{output['benchmark']}"
    )

    print(
        f"Schema version: "
        f"{output['schema_version']}"
    )

    print(
        f"Contracts: "
        f"{stats['contracts']}"
    )

    print(
        f"Question records: "
        f"{stats['question_records']}"
    )

    print(
        f"Clause spans: "
        f"{stats['clause_spans']}"
    )

    print(
        f"Ground truth answers: "
        f"{stats['ground_truth_answers']}"
    )

    print(
        f"Answered questions: "
        f"{stats['answered_questions']}"
    )

    print(
        f"Unanswered questions: "
        f"{stats['unanswered_questions']}"
    )

    print(
        f"Valid evidence spans: "
        f"{stats['valid_evidence_spans']}"
    )

    print(
        f"Invalid evidence spans: "
        f"{stats['invalid_evidence_spans']}"
    )

    print(
        f"Citations: "
        f"{stats['citations']}"
    )

    print(
        f"Risk records: "
        f"{stats['risk_records']}"
    )

    print()

    print(
        "UNIFIED SCHEMA"
    )

    print(
        "--------------"
    )

    print(
        "Document ID"
    )

    print(
        "    -> Clause Span"
    )

    print(
        "        -> Question"
    )

    print(
        "            -> Ground Truth Answer"
    )

    print(
        "                -> Citation"
    )

    print(
        "                    -> Risk"
    )

    print()

    print(
        f"Output: {output_path}"
    )


if __name__ == "__main__":
    main()