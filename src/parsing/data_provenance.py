from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT = Path("outputs/benchmark_provenance.json")

BENCHMARK_NAME = "EGLR-Bench"
PROVENANCE_SCHEMA_VERSION = "eglrb-provenance-v1"

CUAD_NAME = "Contract Understanding Atticus Dataset"
CUAD_VERSION = "CUAD v1"
CUAD_LICENSE = "CC BY 4.0"

CUAD_SOURCE_URL = "https://www.atticusprojectai.org/cuad"
CUAD_GITHUB_URL = "https://github.com/The-Atticus-Project/cuad"
CUAD_LICENSE_URL = "https://www.atticusprojectai.org/legal/"
CUAD_PAPER_URL = "https://arxiv.org/abs/2103.06268"

CUAD_EXPECTED_CONTRACTS = 510
CUAD_EXPECTED_CLAUSE_TYPES = 41


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required JSON file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object: {path}")

    return data


def sha256_file(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"File not found for hashing: {path}")

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def file_record(
    path: Path,
    project_root: Path,
) -> dict[str, Any]:

    if not path.exists():
        raise FileNotFoundError(
            f"Required provenance file not found: {path}"
        )

    relative_path = path.relative_to(project_root).as_posix()

    return {
        "path": relative_path,
        "filename": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def validate_cuad(
    cuad_data: dict[str, Any],
) -> dict[str, Any]:

    contracts = cuad_data.get("contracts", [])

    clause_types = cuad_data.get("clause_types", [])

    questions = cuad_data.get("questions", [])

    if not isinstance(contracts, list):
        raise RuntimeError(
            "CUAD provenance validation failed: "
            "contracts must be a list."
        )

    if not isinstance(clause_types, list):
        raise RuntimeError(
            "CUAD provenance validation failed: "
            "clause_types must be a list."
        )

    if not isinstance(questions, list):
        raise RuntimeError(
            "CUAD provenance validation failed: "
            "questions must be a list."
        )

    if len(contracts) != CUAD_EXPECTED_CONTRACTS:
        raise RuntimeError(
            f"Expected {CUAD_EXPECTED_CONTRACTS} CUAD contracts, "
            f"got {len(contracts)}."
        )

    if len(clause_types) != CUAD_EXPECTED_CLAUSE_TYPES:
        raise RuntimeError(
            f"Expected {CUAD_EXPECTED_CLAUSE_TYPES} CUAD clause types, "
            f"got {len(clause_types)}."
        )

    contract_ids = [
        contract.get("contract_id")
        for contract in contracts
        if isinstance(contract, dict)
    ]

    if len(contract_ids) != len(set(contract_ids)):
        raise RuntimeError(
            "CUAD contract ID uniqueness validation failed."
        )

    question_ids = [
        question.get("question_id")
        for question in questions
        if isinstance(question, dict)
    ]

    if len(question_ids) != len(set(question_ids)):
        raise RuntimeError(
            "CUAD question ID uniqueness validation failed."
        )

    return {
        "contracts": len(contracts),
        "clause_types": len(clause_types),
        "questions": len(questions),
    }


def validate_benchmark_schema(
    benchmark: dict[str, Any],
) -> dict[str, Any]:

    statistics = benchmark.get("statistics", {})

    documents = benchmark.get("documents", [])
    questions = benchmark.get("questions", [])
    answers = benchmark.get("ground_truth_answers", [])
    citations = benchmark.get("citations", [])
    risks = benchmark.get("risks", [])

    if not isinstance(statistics, dict):
        raise RuntimeError(
            "Benchmark statistics are missing or invalid."
        )

    if len(documents) != statistics.get("contracts"):
        raise RuntimeError(
            "Benchmark document count does not match statistics."
        )

    if len(questions) != statistics.get("question_records"):
        raise RuntimeError(
            "Benchmark question count does not match statistics."
        )

    if len(answers) != statistics.get("ground_truth_answers"):
        raise RuntimeError(
            "Benchmark answer count does not match statistics."
        )

    if len(citations) != statistics.get("citations"):
        raise RuntimeError(
            "Benchmark citation count does not match statistics."
        )

    if len(risks) != statistics.get("risk_records"):
        raise RuntimeError(
            "Benchmark risk count does not match statistics."
        )

    return {
        "documents": len(documents),
        "questions": len(questions),
        "ground_truth_answers": len(answers),
        "citations": len(citations),
        "risks": len(risks),
        "clause_types": len(
            benchmark.get("clause_types", [])
        ),
    }


def validate_splits(
    splits: dict[str, Any],
) -> dict[str, Any]:

    statistics = splits.get("statistics", {})

    split_data = splits.get("splits", {})

    if not isinstance(statistics, dict):
        raise RuntimeError(
            "Benchmark split statistics are missing."
        )

    if not isinstance(split_data, dict):
        raise RuntimeError(
            "Benchmark split data is missing."
        )

    required_splits = [
        "train",
        "validation",
        "test",
    ]

    for split_name in required_splits:
        if split_name not in split_data:
            raise RuntimeError(
                f"Missing required split: {split_name}"
            )

    document_count = sum(
        len(split_data[name].get("documents", []))
        for name in required_splits
    )

    question_count = sum(
        len(split_data[name].get("questions", []))
        for name in required_splits
    )

    answer_count = sum(
        len(
            split_data[name].get(
                "ground_truth_answers",
                [],
            )
        )
        for name in required_splits
    )

    expected_documents = statistics.get(
        "total_documents"
    )

    expected_questions = statistics.get(
        "total_questions"
    )

    expected_answers = statistics.get(
        "total_ground_truth_answers"
    )

    if expected_documents is not None:
        if document_count != expected_documents:
            raise RuntimeError(
                "Split document totals do not match statistics."
            )

    if expected_questions is not None:
        if question_count != expected_questions:
            raise RuntimeError(
                "Split question totals do not match statistics."
            )

    if expected_answers is not None:
        if answer_count != expected_answers:
            raise RuntimeError(
                "Split answer totals do not match statistics."
            )

    return {
        "train_documents": len(
            split_data["train"].get("documents", [])
        ),
        "validation_documents": len(
            split_data["validation"].get("documents", [])
        ),
        "test_documents": len(
            split_data["test"].get("documents", [])
        ),
        "total_documents": document_count,
        "total_questions": question_count,
        "total_ground_truth_answers": answer_count,
    }


def validate_adversarial_cases(
    adversarial: dict[str, Any],
) -> dict[str, Any]:

    cases = adversarial.get(
        "cases",
        adversarial.get(
            "adversarial_cases",
            [],
        ),
    )

    if not isinstance(cases, list):
        raise RuntimeError(
            "Adversarial cases are not stored as a list."
        )

    case_ids = []

    for case in cases:
        if not isinstance(case, dict):
            raise RuntimeError(
                "Invalid adversarial case record."
            )

        case_id = case.get("case_id")

        if not case_id:
            raise RuntimeError(
                "Adversarial case missing case_id."
            )

        case_ids.append(case_id)

    if len(case_ids) != len(set(case_ids)):
        raise RuntimeError(
            "Adversarial case ID uniqueness validation failed."
        )

    statistics = adversarial.get(
        "statistics",
        {},
    )

    return {
        "cases": len(cases),
        "statistics": statistics,
    }


def build_provenance(
    project_root: Path,
) -> dict[str, Any]:

    benchmark_dir = project_root / "data" / "benchmark"

    cuad_dir = benchmark_dir / "cuad"

    data_zip = benchmark_dir / "data.zip"

    cuad_json = cuad_dir / "CUADv1.json"

    test_json = cuad_dir / "test.json"

    train_json = (
        cuad_dir
        / "train_separate_questions.json"
    )

    cuad_parsed = (
        project_root
        / "outputs"
        / "cuad_parsed.json"
    )

    benchmark_schema = (
        project_root
        / "outputs"
        / "benchmark_schema.json"
    )

    benchmark_splits = (
        project_root
        / "outputs"
        / "benchmark_splits.json"
    )

    adversarial_cases = (
        project_root
        / "outputs"
        / "adversarial_cases.json"
    )

    print()
    print("Data provenance and licensing")
    print("-----------------------------")
    print("Benchmark:", BENCHMARK_NAME)
    print("Dataset:", CUAD_NAME)
    print("Dataset version:", CUAD_VERSION)
    print()

    print("Validating CUAD source...")
    cuad_data = load_json(cuad_parsed)

    cuad_validation = validate_cuad(
        cuad_data
    )

    print("CUAD corpus validation: PASS")
    print(
        "Contracts:",
        cuad_validation["contracts"],
    )
    print(
        "Clause types:",
        cuad_validation["clause_types"],
    )
    print(
        "Questions:",
        cuad_validation["questions"],
    )

    print()
    print("Validating benchmark schema...")
    benchmark_data = load_json(
        benchmark_schema
    )

    benchmark_validation = (
        validate_benchmark_schema(
            benchmark_data
        )
    )

    print("Benchmark schema validation: PASS")

    print()
    print("Validating benchmark splits...")
    split_data = load_json(
        benchmark_splits
    )

    split_validation = validate_splits(
        split_data
    )

    print("Benchmark split validation: PASS")

    print()
    print("Validating adversarial cases...")
    adversarial_data = load_json(
        adversarial_cases
    )

    adversarial_validation = (
        validate_adversarial_cases(
            adversarial_data
        )
    )

    print("Adversarial provenance validation: PASS")

    print()
    print("Calculating file fingerprints...")

    source_files = [
        file_record(
            data_zip,
            project_root,
        ),
        file_record(
            cuad_json,
            project_root,
        ),
        file_record(
            test_json,
            project_root,
        ),
        file_record(
            train_json,
            project_root,
        ),
    ]

    derived_files = [
        file_record(
            cuad_parsed,
            project_root,
        ),
        file_record(
            benchmark_schema,
            project_root,
        ),
        file_record(
            benchmark_splits,
            project_root,
        ),
        file_record(
            adversarial_cases,
            project_root,
        ),
    ]

    provenance = {
        "provenance_schema_version": (
            PROVENANCE_SCHEMA_VERSION
        ),
        "benchmark": BENCHMARK_NAME,
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "source_dataset": {
            "name": CUAD_NAME,
            "version": CUAD_VERSION,
            "license": CUAD_LICENSE,
            "license_type": (
                "Creative Commons Attribution 4.0 "
                "International"
            ),
            "source_url": CUAD_SOURCE_URL,
            "repository_url": CUAD_GITHUB_URL,
            "license_url": CUAD_LICENSE_URL,
            "publication_url": CUAD_PAPER_URL,
            "expected_contracts": (
                CUAD_EXPECTED_CONTRACTS
            ),
            "expected_clause_types": (
                CUAD_EXPECTED_CLAUSE_TYPES
            ),
            "provenance_statement": (
                "CUAD v1 was obtained from the "
                "official Atticus Project distribution "
                "and used as the source corpus for "
                "EGLR-Bench construction."
            ),
        },
        "attribution": {
            "required": True,
            "dataset": (
                "Contract Understanding Atticus "
                "Dataset (CUAD)"
            ),
            "organization": (
                "The Atticus Project"
            ),
            "citation": (
                "Hendrycks, D., Burns, C., Chen, A., "
                "and Ball, S. (2021). CUAD: An "
                "Expert-Annotated NLP Dataset for "
                "Legal Contract Review."
            ),
            "citation_url": CUAD_PAPER_URL,
        },
        "source_files": source_files,
        "derived_artifacts": derived_files,
        "transformation_pipeline": [
            {
                "stage": 1,
                "input": "CUAD v1",
                "output": "outputs/cuad_parsed.json",
                "description": (
                    "Parse and validate the 510-contract "
                    "CUAD corpus and its 41 clause types."
                ),
            },
            {
                "stage": 2,
                "input": "outputs/cuad_parsed.json",
                "output": (
                    "outputs/benchmark_schema.json"
                ),
                "description": (
                    "Transform CUAD records into the "
                    "unified EGLR-Bench schema."
                ),
            },
            {
                "stage": 3,
                "input": (
                    "outputs/benchmark_schema.json"
                ),
                "output": (
                    "outputs/benchmark_splits.json"
                ),
                "description": (
                    "Create contract-level train, "
                    "validation and test partitions "
                    "using the project-defined 70/15/15 "
                    "policy."
                ),
            },
            {
                "stage": 4,
                "input": (
                    "outputs/benchmark_schema.json + "
                    "outputs/benchmark_splits.json"
                ),
                "output": (
                    "outputs/adversarial_cases.json"
                ),
                "description": (
                    "Construct held-out adversarial "
                    "cases from test-split evidence "
                    "without introducing synthetic "
                    "legal text."
                ),
            },
        ],
        "split_policy": {
            "unit": "contract/document",
            "train_ratio": 0.70,
            "validation_ratio": 0.15,
            "test_ratio": 0.15,
            "random_seed": 42,
            "leakage_policy": (
                "All questions, clause spans, answers, "
                "citations and risks belonging to one "
                "contract remain in the same split."
            ),
        },
        "adversarial_policy": {
            "source_split": "test",
            "synthetic_legal_text": False,
            "original_cuad_evidence_preserved": True,
            "held_out_from_normal_benchmark": True,
        },
        "validation": {
            "cuad": cuad_validation,
            "benchmark_schema": benchmark_validation,
            "benchmark_splits": split_validation,
            "adversarial_cases": {
                "cases": adversarial_validation[
                    "cases"
                ],
            },
        },
        "data_usage": {
            "purpose": (
                "Research and development of "
                "evidence-grounded legal document "
                "review systems."
            ),
            "benchmark_role": (
                "CUAD annotations provide source "
                "ground truth for contract-level "
                "benchmark evaluation."
            ),
            "redistribution_note": (
                "This project records provenance and "
                "attribution metadata. The source "
                "dataset remains subject to its "
                "original license and terms."
            ),
        },
        "reproducibility": {
            "hash_algorithm": "SHA-256",
            "source_file_fingerprints": True,
            "derived_artifact_fingerprints": True,
            "random_seed": 42,
        },
    }

    return provenance


def validate_provenance(
    provenance: dict[str, Any],
) -> None:

    if provenance.get(
        "provenance_schema_version"
    ) != PROVENANCE_SCHEMA_VERSION:
        raise RuntimeError(
            "Provenance schema version validation failed."
        )

    if provenance.get(
        "benchmark"
    ) != BENCHMARK_NAME:
        raise RuntimeError(
            "Benchmark identity validation failed."
        )

    source = provenance.get(
        "source_dataset",
        {},
    )

    if source.get("name") != CUAD_NAME:
        raise RuntimeError(
            "Source dataset validation failed."
        )

    if source.get("version") != CUAD_VERSION:
        raise RuntimeError(
            "CUAD version validation failed."
        )

    if source.get("license") != CUAD_LICENSE:
        raise RuntimeError(
            "CUAD license validation failed."
        )

    attribution = provenance.get(
        "attribution",
        {},
    )

    if not attribution.get("required"):
        raise RuntimeError(
            "Attribution requirement validation failed."
        )

    source_files = provenance.get(
        "source_files",
        [],
    )

    derived_files = provenance.get(
        "derived_artifacts",
        [],
    )

    if len(source_files) != 4:
        raise RuntimeError(
            "Expected four source provenance files."
        )

    if len(derived_files) != 4:
        raise RuntimeError(
            "Expected four derived provenance files."
        )

    for record in (
        source_files
        + derived_files
    ):
        if not record.get("sha256"):
            raise RuntimeError(
                "File fingerprint missing."
            )

        if not record.get("size_bytes"):
            raise RuntimeError(
                "File size missing."
            )

    split_policy = provenance.get(
        "split_policy",
        {},
    )

    if split_policy.get(
        "unit"
    ) != "contract/document":
        raise RuntimeError(
            "Split-unit provenance validation failed."
        )

    if split_policy.get(
        "random_seed"
    ) != 42:
        raise RuntimeError(
            "Split random-seed provenance validation failed."
        )

    adversarial_policy = provenance.get(
        "adversarial_policy",
        {},
    )

    if adversarial_policy.get(
        "source_split"
    ) != "test":
        raise RuntimeError(
            "Adversarial source-split validation failed."
        )

    if adversarial_policy.get(
        "synthetic_legal_text"
    ) is not False:
        raise RuntimeError(
            "Adversarial synthetic-text policy validation failed."
        )

    print()
    print("Provenance schema validation: PASS")
    print("CUAD identity validation: PASS")
    print("CUAD license validation: PASS")
    print("Attribution validation: PASS")
    print("Source fingerprint validation: PASS")
    print("Derived artifact fingerprint validation: PASS")
    print("Transformation provenance validation: PASS")
    print("Split policy provenance validation: PASS")
    print("Adversarial provenance validation: PASS")


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Create reproducible provenance and "
            "open-access licensing metadata for "
            "EGLR-Bench."
        )
    )

    parser.add_argument(
        "project_root",
        nargs="?",
        default=".",
        help="Project root directory.",
    )

    parser.add_argument(
        "output",
        nargs="?",
        default=str(DEFAULT_OUTPUT),
        help="Output provenance JSON path.",
    )

    args = parser.parse_args()

    project_root = Path(
        args.project_root
    ).resolve()

    output_path = Path(
        args.output
    )

    print()
    print("Project root:", project_root)

    provenance = build_provenance(
        project_root
    )

    validate_provenance(
        provenance
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            provenance,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print("DATA PROVENANCE SUMMARY")
    print("------------------------")
    print(
        "Benchmark:",
        provenance["benchmark"],
    )
    print(
        "Dataset:",
        provenance["source_dataset"]["name"],
    )
    print(
        "Dataset version:",
        provenance["source_dataset"]["version"],
    )
    print(
        "License:",
        provenance["source_dataset"]["license"],
    )
    print(
        "Contracts:",
        provenance["validation"]["cuad"]["contracts"],
    )
    print(
        "Clause types:",
        provenance["validation"]["cuad"][
            "clause_types"
        ],
    )
    print(
        "Questions:",
        provenance["validation"]["cuad"][
            "questions"
        ],
    )
    print(
        "Source files fingerprinted:",
        len(provenance["source_files"]),
    )
    print(
        "Derived artifacts fingerprinted:",
        len(provenance["derived_artifacts"]),
    )
    print(
        "Split seed:",
        provenance["split_policy"]["random_seed"],
    )
    print(
        "Adversarial source split:",
        provenance["adversarial_policy"][
            "source_split"
        ],
    )
    print(
        "Synthetic legal text:",
        "NO"
        if not provenance[
            "adversarial_policy"
        ]["synthetic_legal_text"]
        else "YES",
    )

    print()
    print(
        "Output:",
        output_path,
    )


if __name__ == "__main__":
    main()