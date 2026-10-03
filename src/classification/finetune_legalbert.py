from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.preprocessing import MultiLabelBinarizer
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models" / "phase8_legalbert"

BENCHMARK_SPLITS_PATH = (
    OUTPUTS_DIR / "benchmark_splits.json"
)

CUAD_PARSED_PATH = (
    OUTPUTS_DIR / "cuad_parsed.json"
)

SEED = 42

MODEL_NAME = "nlpaueb/legal-bert-base-uncased"

EXPECTED_CATEGORIES = 41

EXPECTED_TRAIN_DOCUMENTS = 357
EXPECTED_VALIDATION_DOCUMENTS = 76
EXPECTED_TEST_DOCUMENTS = 77


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed: int = SEED) -> None:
    """Set deterministic seeds where practical."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# JSON LOADING
# ============================================================

def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON object."""

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        data = json.load(handle)

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected JSON object in {path}"
        )

    return data


# ============================================================
# DOCUMENT ID EXTRACTION
# ============================================================

def extract_document_ids(
    split_data: dict[str, Any],
) -> set[str]:
    """
    Extract document IDs from a benchmark split.

    Supports either:
    - list[str]
    - list[dict]
    """

    raw_documents = split_data.get(
        "documents",
        [],
    )

    document_ids: set[str] = set()

    for document in raw_documents:

        if isinstance(document, str):
            document_ids.add(document)

        elif isinstance(document, dict):

            document_id = (
                document.get("document_id")
                or document.get("contract_id")
                or document.get("id")
            )

            if isinstance(
                document_id,
                str,
            ):
                document_ids.add(document_id)

    return document_ids


# ============================================================
# PARAGRAPH MAP
# ============================================================

def build_paragraph_map(
    cuad_data: dict[str, Any],
) -> dict[tuple[str, int], str]:
    """
    Build:

        (document_id, paragraph_index) -> paragraph text
    """

    paragraph_map: dict[
        tuple[str, int],
        str,
    ] = {}

    contracts = cuad_data.get(
        "contracts",
        [],
    )

    if not isinstance(contracts, list):
        raise ValueError(
            "cuad_parsed.json 'contracts' must be a list."
        )

    for contract in contracts:

        if not isinstance(contract, dict):
            continue

        document_id = (
            contract.get("contract_id")
            or contract.get("document_id")
        )

        if not isinstance(
            document_id,
            str,
        ):
            continue

        paragraphs = contract.get(
            "paragraphs",
            [],
        )

        if not isinstance(
            paragraphs,
            list,
        ):
            continue

        for paragraph in paragraphs:

            if not isinstance(
                paragraph,
                dict,
            ):
                continue

            paragraph_index = paragraph.get(
                "paragraph_index"
            )

            context = paragraph.get(
                "context",
                ""
            )

            if not isinstance(
                paragraph_index,
                int,
            ):
                continue

            if not isinstance(
                context,
                str,
            ):
                continue

            context = context.strip()

            if not context:
                continue

            paragraph_map[
                (
                    document_id,
                    paragraph_index,
                )
            ] = context

    return paragraph_map


# ============================================================
# QUESTION -> ANSWER LOCATION MAP
# ============================================================

def build_question_answer_map(
    split_data: dict[str, Any],
) -> dict[str, list[tuple[str, int]]]:
    """
    Build:

        question_id -> [
            (document_id, paragraph_index),
            ...
        ]

    using valid ground-truth answers.
    """

    answer_map: dict[
        str,
        list[tuple[str, int]],
    ] = {}

    ground_truth_answers = split_data.get(
        "ground_truth_answers",
        [],
    )

    if not isinstance(
        ground_truth_answers,
        list,
    ):
        raise ValueError(
            "ground_truth_answers must be a list."
        )

    for answer in ground_truth_answers:

        if not isinstance(
            answer,
            dict,
        ):
            continue

        question_id = answer.get(
            "question_id"
        )

        document_id = answer.get(
            "document_id"
        )

        paragraph_index = answer.get(
            "paragraph_index"
        )

        if not isinstance(
            question_id,
            str,
        ):
            continue

        if not isinstance(
            document_id,
            str,
        ):
            continue

        if not isinstance(
            paragraph_index,
            int,
        ):
            continue

        answer_map.setdefault(
            question_id,
            [],
        ).append(
            (
                document_id,
                paragraph_index,
            )
        )

    return answer_map


# ============================================================
# PARAGRAPH LABEL CONSTRUCTION
# ============================================================

def build_paragraph_labels(
    split_data: dict[str, Any],
    paragraph_map: dict[tuple[str, int], str],
) -> dict[
    tuple[str, int],
    set[str],
]:
    """
    Construct multi-label CUAD targets.

    Each paragraph may contain zero, one, or multiple
    CUAD clause categories.
    """

    question_answer_map = (
        build_question_answer_map(
            split_data
        )
    )

    paragraph_labels: dict[
        tuple[str, int],
        set[str],
    ] = {}

    clause_spans = split_data.get(
        "clause_spans",
        [],
    )

    if not isinstance(
        clause_spans,
        list,
    ):
        raise ValueError(
            "clause_spans must be a list."
        )

    for span in clause_spans:

        if not isinstance(
            span,
            dict,
        ):
            continue

        if span.get(
            "span_status"
        ) != "has_answer":
            continue

        clause_type = span.get(
            "clause_type"
        )

        question_id = span.get(
            "question_id"
        )

        if not isinstance(
            clause_type,
            str,
        ):
            continue

        if not isinstance(
            question_id,
            str,
        ):
            continue

        locations = question_answer_map.get(
            question_id,
            [],
        )

        for location in locations:

            if location not in paragraph_map:
                continue

            paragraph_labels.setdefault(
                location,
                set(),
            ).add(
                clause_type
            )

    return paragraph_labels


# ============================================================
# SPLIT DATASET CONSTRUCTION
# ============================================================

def build_split_dataset(
    split_data: dict[str, Any],
    paragraph_map: dict[tuple[str, int], str],
) -> tuple[
    list[str],
    list[set[str]],
]:
    """
    Build text + multi-label targets for one split.
    """

    document_ids = extract_document_ids(
        split_data
    )

    if not document_ids:
        raise ValueError(
            "No document IDs found in split."
        )

    paragraph_labels = (
        build_paragraph_labels(
            split_data,
            paragraph_map,
        )
    )

    texts: list[str] = []
    labels: list[set[str]] = []

    for (
        key,
        text,
    ) in paragraph_map.items():

        document_id, _ = key

        if document_id not in document_ids:
            continue

        texts.append(text)

        labels.append(
            paragraph_labels.get(
                key,
                set(),
            )
        )

    return texts, labels


# ============================================================
# CATEGORY DISCOVERY
# ============================================================

def discover_categories(
    cuad_data: dict[str, Any],
    benchmark_data: dict[str, Any],
) -> list[str]:
    """
    Prefer the authoritative CUAD category list from
    cuad_parsed.json.

    Fall back to clause_spans if required.
    """

    categories = cuad_data.get(
        "clause_types",
        [],
    )

    if isinstance(
        categories,
        list,
    ):
        categories = [
            category
            for category in categories
            if isinstance(
                category,
                str,
            )
        ]

        if len(categories) == EXPECTED_CATEGORIES:
            return sorted(
                set(categories)
            )

    discovered: set[str] = set()

    splits = benchmark_data.get(
        "splits",
        {},
    )

    for split_data in splits.values():

        if not isinstance(
            split_data,
            dict,
        ):
            continue

        for span in split_data.get(
            "clause_spans",
            [],
        ):

            if not isinstance(
                span,
                dict,
            ):
                continue

            clause_type = span.get(
                "clause_type"
            )

            if isinstance(
                clause_type,
                str,
            ):
                discovered.add(
                    clause_type
                )

    return sorted(discovered)


# ============================================================
# POSITIVE CLASS WEIGHTS
# ============================================================

def calculate_pos_weights(
    binary_train_labels: np.ndarray,
) -> torch.Tensor:
    """
    Calculate positive-class weights from the training
    labels only.

    Formula:

        pos_weight = negative_count / positive_count

    Categories with no positive training examples receive
    weight 1.0 to avoid division by zero.
    """

    if binary_train_labels.ndim != 2:
        raise ValueError(
            "Training label matrix must be 2-dimensional."
        )

    sample_count = binary_train_labels.shape[0]

    positive_counts = (
        binary_train_labels.sum(
            axis=0
        )
    )

    negative_counts = (
        sample_count
        - positive_counts
    )

    weights = np.ones(
        binary_train_labels.shape[1],
        dtype=np.float32,
    )

    for index in range(
        binary_train_labels.shape[1]
    ):

        positive_count = (
            positive_counts[index]
        )

        negative_count = (
            negative_counts[index]
        )

        if positive_count > 0 and negative_count > 0:

            weights[index] = (
                negative_count
                / positive_count
            )

        else:
              weights[index] = 1.0

    return torch.tensor(
        weights,
        dtype=torch.float32,
    )


# ============================================================
# SELF TEST
# ============================================================

def run_self_test() -> None:

    print()
    print(
        "PHASE 8 TASK 2 - LEGALBERT SELF-TEST"
    )
    print(
        "=========================================="
    )

    set_seed()

    # --------------------------------------------------------
    # 1. File availability
    # --------------------------------------------------------

    benchmark_data = load_json(
        BENCHMARK_SPLITS_PATH
    )

    cuad_data = load_json(
        CUAD_PARSED_PATH
    )

    print(
        "Validation - benchmark files: PASS"
    )

    # --------------------------------------------------------
    # 2. Benchmark structure
    # --------------------------------------------------------

    splits = benchmark_data.get(
        "splits"
    )

    if not isinstance(
        splits,
        dict,
    ):
        raise ValueError(
            "Benchmark splits structure is invalid."
        )

    required_splits = {
        "train",
        "validation",
        "test",
    }

    if not required_splits.issubset(
        splits.keys()
    ):
        raise ValueError(
            "Missing train/validation/test split."
        )

    print(
        "Validation - benchmark structure: PASS"
    )

    # --------------------------------------------------------
    # 3. Paragraph map
    # --------------------------------------------------------

    paragraph_map = build_paragraph_map(
        cuad_data
    )

    if not paragraph_map:
        raise ValueError(
            "Paragraph map is empty."
        )

    print(
        "Validation - paragraph map: PASS "
        f"({len(paragraph_map)} paragraphs)"
    )

    # --------------------------------------------------------
    # 4. Categories
    # --------------------------------------------------------

    categories = discover_categories(
        cuad_data,
        benchmark_data,
    )

    print(
        f"Discovered CUAD categories: "
        f"{len(categories)}"
    )

    if len(categories) != EXPECTED_CATEGORIES:
        raise ValueError(
            f"Expected {EXPECTED_CATEGORIES} "
            f"categories, found {len(categories)}."
        )

    print(
        "Validation - 41 CUAD categories: PASS"
    )

    # --------------------------------------------------------
    # 5. Document splits
    # --------------------------------------------------------

    train_document_ids = extract_document_ids(
        splits["train"]
    )

    validation_document_ids = extract_document_ids(
        splits["validation"]
    )

    test_document_ids = extract_document_ids(
        splits["test"]
    )

    if len(train_document_ids) != EXPECTED_TRAIN_DOCUMENTS:
        raise ValueError(
            "Unexpected training document count."
        )

    if (
        len(validation_document_ids)
        != EXPECTED_VALIDATION_DOCUMENTS
    ):
        raise ValueError(
            "Unexpected validation document count."
        )

    if len(test_document_ids) != EXPECTED_TEST_DOCUMENTS:
        raise ValueError(
            "Unexpected test document count."
        )

    print(
        "Validation - train documents: PASS "
        f"({len(train_document_ids)})"
    )

    print(
        "Validation - validation documents: PASS "
        f"({len(validation_document_ids)})"
    )

    print(
        "Validation - test documents: PASS "
        f"({len(test_document_ids)})"
    )

    # --------------------------------------------------------
    # 6. No document leakage
    # --------------------------------------------------------

    if (
        train_document_ids
        & validation_document_ids
    ):
        raise ValueError(
            "Train/validation document leakage detected."
        )

    if (
        train_document_ids
        & test_document_ids
    ):
        raise ValueError(
            "Train/test document leakage detected."
        )

    if (
        validation_document_ids
        & test_document_ids
    ):
        raise ValueError(
            "Validation/test document leakage detected."
        )

    print(
        "Validation - document split isolation: PASS"
    )

    # --------------------------------------------------------
    # 7. Build datasets
    # --------------------------------------------------------

    train_texts, train_labels = (
        build_split_dataset(
            splits["train"],
            paragraph_map,
        )
    )

    validation_texts, validation_labels = (
        build_split_dataset(
            splits["validation"],
            paragraph_map,
        )
    )

    test_texts, test_labels = (
        build_split_dataset(
            splits["test"],
            paragraph_map,
        )
    )

    print(
        "Training examples: "
        f"{len(train_texts)}"
    )

    print(
        "Validation examples: "
        f"{len(validation_texts)}"
    )

    print(
        "Test examples: "
        f"{len(test_texts)}"
    )

    if not train_texts:
        raise ValueError(
            "Training dataset is empty."
        )

    if not validation_texts:
        raise ValueError(
            "Validation dataset is empty."
        )

    if not test_texts:
        raise ValueError(
            "Test dataset is empty."
        )

    print(
        "Validation - classification dataset construction: PASS"
    )

    # --------------------------------------------------------
    # 8. Multi-label binarization
    # --------------------------------------------------------

    label_binarizer = MultiLabelBinarizer(
        classes=categories
    )

    train_matrix = (
        label_binarizer.fit_transform(
            train_labels
        )
    )

    validation_matrix = (
        label_binarizer.transform(
            validation_labels
        )
    )

    test_matrix = (
        label_binarizer.transform(
            test_labels
        )
    )

    if train_matrix.shape[1] != EXPECTED_CATEGORIES:
        raise ValueError(
            "Training target matrix does not "
            "contain 41 labels."
        )

    if validation_matrix.shape[1] != EXPECTED_CATEGORIES:
        raise ValueError(
            "Validation target matrix does not "
            "contain 41 labels."
        )

    if test_matrix.shape[1] != EXPECTED_CATEGORIES:
        raise ValueError(
            "Test target matrix does not "
            "contain 41 labels."
        )

    print(
        "Multi-label target matrix: "
        f"{train_matrix.shape}"
    )

    print(
        "Validation - 41-label target matrix: PASS"
    )

    # --------------------------------------------------------
    # 9. Positive class weights
    # --------------------------------------------------------

    pos_weights = calculate_pos_weights(
        train_matrix
    )

    if pos_weights.shape[0] != EXPECTED_CATEGORIES:
        raise ValueError(
            "Incorrect positive-weight vector size."
        )

    if not torch.isfinite(
        pos_weights
    ).all():
        raise ValueError(
            "Non-finite class weights detected."
        )

    if (pos_weights <= 0).any():
        raise ValueError(
            "Non-positive class weights detected."
        )

    print(
        "Class-weight vector shape: "
        f"{tuple(pos_weights.shape)}"
    )

    print(
        "Class-weight range: "
        f"{pos_weights.min().item():.4f} - "
        f"{pos_weights.max().item():.4f}"
    )

    print(
        "Validation - training-only class weights: PASS"
    )

    # --------------------------------------------------------
    # 10. Tokenizer
    # --------------------------------------------------------

    print()
    print(
        "LOADING LEGALBERT TOKENIZER"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    print(
        "Tokenizer loading: PASS"
    )

    # --------------------------------------------------------
    # 11. Model configuration
    # --------------------------------------------------------

    print()
    print(
        "LOADING LEGALBERT CONFIGURATION"
    )

    config = AutoConfig.from_pretrained(
        MODEL_NAME,
        num_labels=EXPECTED_CATEGORIES,
        problem_type=(
            "multi_label_classification"
        ),
    )

    if config.num_labels != EXPECTED_CATEGORIES:
        raise ValueError(
            "LegalBERT configuration does not "
            "contain 41 output labels."
        )

    print(
        "Model configuration: PASS "
        f"({config.num_labels} labels)"
    )

    # --------------------------------------------------------
    # 12. Model loading
    # --------------------------------------------------------

    print()
    print(
        "LOADING LEGALBERT MODEL"
    )

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            MODEL_NAME,
            config=config,
        )
    )

    print(
        "Model loading: PASS"
    )

    # --------------------------------------------------------
    # 13. Forward pass
    # --------------------------------------------------------

    sample_text = train_texts[0]

    encoded = tokenizer(
        sample_text,
        truncation=True,
        padding=True,
        max_length=512,
        return_tensors="pt",
    )

    with torch.no_grad():

        outputs = model(
            **encoded
        )

    logits = outputs.logits

    if logits.shape[0] != 1:
        raise ValueError(
            "Unexpected batch dimension."
        )

    if logits.shape[1] != EXPECTED_CATEGORIES:
        raise ValueError(
            "Unexpected LegalBERT output dimension."
        )

    print(
        "Forward-pass logits shape: "
        f"{tuple(logits.shape)}"
    )

    print(
        "Validation - LegalBERT forward pass: PASS"
    )

    # --------------------------------------------------------
    # 14. Weighted BCE loss
    # --------------------------------------------------------

    labels = torch.tensor(
        train_matrix[0:1],
        dtype=torch.float32,
    )

    loss_function = torch.nn.BCEWithLogitsLoss(
        pos_weight=pos_weights
    )

    loss = loss_function(
        logits,
        labels,
    )

    if not torch.isfinite(loss):
        raise ValueError(
            "Weighted BCE loss is not finite."
        )

    print(
        "Weighted BCE loss: "
        f"{loss.item():.6f}"
    )

    print(
        "Validation - weighted BCEWithLogitsLoss: PASS"
    )

    # --------------------------------------------------------
    # 15. Device check
    # --------------------------------------------------------

    print()

    if torch.cuda.is_available():

        print(
            "CUDA available: True"
        )

        print(
            "GPU: "
            f"{torch.cuda.get_device_name(0)}"
        )

    else:

        print(
            "CUDA available: False"
        )

        print(
            "GPU: CPU-only environment"
        )

    print()
    print(
        "PHASE 8 TASK 2 SELF-TEST: PASS"
    )


# ============================================================
# CLI
# ============================================================

def main() -> None:

    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Phase 8 Task 2 - LegalBERT "
            "fine-tuning"
        )
    )

    parser.add_argument(
        "--self-test",
        action="store_true",
        help=(
            "Run validation without "
            "fine-tuning."
        ),
    )

    args = parser.parse_args()

    if args.self_test:
        run_self_test()

    else:
        raise NotImplementedError(
            "Actual LegalBERT fine-tuning is "
            "not enabled yet. Run --self-test first."
        )


if __name__ == "__main__":
    main()