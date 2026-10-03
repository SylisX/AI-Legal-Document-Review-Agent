from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUTS_DIR = PROJECT_ROOT / "outputs"

MODELS_DIR = (
    PROJECT_ROOT
    / "models"
    / "phase8_legalbert"
)

BENCHMARK_SPLITS_PATH = (
    OUTPUTS_DIR
    / "benchmark_splits.json"
)

CUAD_PARSED_PATH = (
    OUTPUTS_DIR
    / "cuad_parsed.json"
)

EVALUATION_DIR = (
    OUTPUTS_DIR
    / "phase8_task3_legalbert_evaluation"
)

METRICS_PATH = (
    EVALUATION_DIR
    / "phase8_task3_legalbert_metrics.json"
)

PREDICTIONS_PATH = (
    EVALUATION_DIR
    / "phase8_task3_legalbert_predictions.json"
)

MODEL_NAME = "nlpaueb/legal-bert-base-uncased"

EXPECTED_CATEGORIES = 41
EXPECTED_TEST_DOCUMENTS = 77

MAX_LENGTH = 512
BATCH_SIZE = 8
THRESHOLD = 0.5


# ============================================================
# JSON
# ============================================================

def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        return json.load(handle)


def save_json(
    path: Path,
    data: Any,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            data,
            handle,
            indent=2,
            ensure_ascii=False,
        )


# ============================================================
# DOCUMENT IDS
# ============================================================

def extract_document_ids(
    split_data: dict[str, Any],
) -> set[str]:

    documents = split_data.get(
        "documents",
        [],
    )

    document_ids: set[str] = set()

    for document in documents:

        if isinstance(
            document,
            str,
        ):
            document_ids.add(document)

        elif isinstance(
            document,
            dict,
        ):

            document_id = (
                document.get("document_id")
                or document.get("contract_id")
                or document.get("id")
            )

            if isinstance(
                document_id,
                str,
            ):
                document_ids.add(
                    document_id
                )

    return document_ids


# ============================================================
# PARAGRAPH MAP
# ============================================================

def build_paragraph_map(
    cuad_data: dict[str, Any],
) -> dict[tuple[str, int], str]:

    paragraph_map: dict[
        tuple[str, int],
        str,
    ] = {}

    contracts = cuad_data.get(
        "contracts",
        [],
    )

    if not isinstance(
        contracts,
        list,
    ):
        raise ValueError(
            "cuad_parsed.json 'contracts' must be a list."
        )

    for contract in contracts:

        if not isinstance(
            contract,
            dict,
        ):
            continue

        # IMPORTANT:
        # CUAD parsed artifact uses contract_id.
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
                "",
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
# CUAD CATEGORY EXTRACTION
# ============================================================

def extract_cuad_categories(
    cuad_data: dict[str, Any],
) -> list[str]:

    raw_categories = cuad_data.get(
        "clause_types",
        [],
    )

    categories: list[str] = []

    for item in raw_categories:

        if isinstance(
            item,
            str,
        ):
            categories.append(item)

        elif isinstance(
            item,
            dict,
        ):

            clause_type = item.get(
                "clause_type"
            )

            if isinstance(
                clause_type,
                str,
            ):
                categories.append(
                    clause_type
                )

    categories = sorted(
        set(categories)
    )

    return categories


# ============================================================
# MODEL LABEL CLASSES
# ============================================================

def load_model_label_classes() -> list[str]:

    label_path = (
        MODELS_DIR
        / "label_classes.json"
    )

    if not label_path.exists():
        raise FileNotFoundError(
            f"Model label_classes.json not found: "
            f"{label_path}"
        )

    data = load_json(
        label_path
    )

    # Support a few reasonable JSON layouts.
    if isinstance(
        data,
        list,
    ):

        labels = data

    elif isinstance(
        data,
        dict,
    ):

        if isinstance(
            data.get("classes"),
            list,
        ):
            labels = data["classes"]

        elif isinstance(
            data.get("label_classes"),
            list,
        ):
            labels = data["label_classes"]

        elif isinstance(
            data.get("categories"),
            list,
        ):
            labels = data["categories"]

        else:
            # Possible {"0": "...", "1": "..."} format.
            try:
                ordered_keys = sorted(
                    data.keys(),
                    key=lambda x: int(x),
                )

                labels = [
                    data[key]
                    for key in ordered_keys
                ]

            except Exception as exc:
                raise ValueError(
                    "Unsupported label_classes.json structure."
                ) from exc

    else:
        raise ValueError(
            "Unsupported label_classes.json format."
        )

    labels = [
        label
        for label in labels
        if isinstance(
            label,
            str,
        )
    ]

    if len(labels) != EXPECTED_CATEGORIES:
        raise ValueError(
            "Expected "
            f"{EXPECTED_CATEGORIES} model labels, "
            f"found {len(labels)}."
        )

    return labels


# ============================================================
# TEST LABEL CONSTRUCTION
# ============================================================

def build_test_labels(
    test_split: dict[str, Any],
    paragraph_map: dict[tuple[str, int], str],
) -> dict[
    tuple[str, int],
    set[str],
]:

    labels: dict[
        tuple[str, int],
        set[str],
    ] = {}

    # --------------------------------------------------------
    # Build clause_span_id -> clause_type
    # --------------------------------------------------------

    span_to_category: dict[
        str,
        str,
    ] = {}

    for span in test_split.get(
        "clause_spans",
        [],
    ):

        if not isinstance(
            span,
            dict,
        ):
            continue

        if span.get(
            "span_status"
        ) != "has_answer":
            continue

        span_id = span.get(
            "clause_span_id"
        )

        clause_type = span.get(
            "clause_type"
        )

        if not isinstance(
            span_id,
            str,
        ):
            continue

        if not isinstance(
            clause_type,
            str,
        ):
            continue

        span_to_category[
            span_id
        ] = clause_type

    # --------------------------------------------------------
    # Map valid answers to paragraph locations
    # --------------------------------------------------------

    answers = test_split.get(
        "ground_truth_answers",
        [],
    )

    for answer in answers:

        if not isinstance(
            answer,
            dict,
        ):
            continue

        if answer.get(
            "answer_status"
        ) != "valid":
            continue

        document_id = answer.get(
            "document_id"
        )

        paragraph_index = answer.get(
            "paragraph_index"
        )

        span_id = answer.get(
            "clause_span_id"
        )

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

        if not isinstance(
            span_id,
            str,
        ):
            continue

        key = (
            document_id,
            paragraph_index,
        )

        if key not in paragraph_map:
            continue

        clause_type = span_to_category.get(
            span_id
        )

        if clause_type is None:
            continue

        labels.setdefault(
            key,
            set(),
        ).add(
            clause_type
        )

    return labels


# ============================================================
# TEST DATASET
# ============================================================

def build_test_dataset(
    test_split: dict[str, Any],
    paragraph_map: dict[tuple[str, int], str],
) -> tuple[
    list[str],
    list[set[str]],
    list[tuple[str, int]],
]:

    test_document_ids = (
        extract_document_ids(
            test_split
        )
    )

    if len(test_document_ids) != EXPECTED_TEST_DOCUMENTS:
        raise ValueError(
            "Expected "
            f"{EXPECTED_TEST_DOCUMENTS} test documents, "
            f"found {len(test_document_ids)}."
        )

    paragraph_labels = (
        build_test_labels(
            test_split,
            paragraph_map,
        )
    )

    texts: list[str] = []
    labels: list[set[str]] = []
    locations: list[
        tuple[str, int]
    ] = []

    # Iterate over the paragraph map and retain
    # only frozen test documents.
    for (
        key,
        text,
    ) in paragraph_map.items():

        document_id, paragraph_index = key

        if document_id not in test_document_ids:
            continue

        texts.append(text)

        labels.append(
            paragraph_labels.get(
                key,
                set(),
            )
        )

        locations.append(
            key
        )

    return (
        texts,
        labels,
        locations,
    )


# ============================================================
# LABEL MATRIX
# ============================================================

def build_label_matrix(
    label_sets: list[set[str]],
    categories: list[str],
) -> np.ndarray:

    category_to_index = {
        category: index
        for index, category
        in enumerate(categories)
    }

    matrix = np.zeros(
        (
            len(label_sets),
            len(categories),
        ),
        dtype=np.int32,
    )

    for row_index, labels in enumerate(
        label_sets
    ):

        for category in labels:

            if category not in category_to_index:
                raise ValueError(
                    "Unknown category found in "
                    f"test labels: {category}"
                )

            matrix[
                row_index,
                category_to_index[
                    category
                ],
            ] = 1

    return matrix


# ============================================================
# BATCH PREDICTION
# ============================================================

def predict(
    model,
    tokenizer,
    texts: list[str],
    device: torch.device,
) -> np.ndarray:

    model.eval()

    all_predictions: list[np.ndarray] = []

    for start in range(
        0,
        len(texts),
        BATCH_SIZE,
    ):

        batch_texts = texts[
            start:start + BATCH_SIZE
        ]

        encoded = tokenizer(
            batch_texts,
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        encoded = {
            key: value.to(device)
            for key, value
            in encoded.items()
        }

        with torch.no_grad():

            outputs = model(
                **encoded
            )

        probabilities = torch.sigmoid(
            outputs.logits
        )

        predictions = (
            probabilities
            >= THRESHOLD
        ).int()

        all_predictions.append(
            predictions.cpu().numpy()
        )

    if not all_predictions:
        return np.empty(
            (
                0,
                EXPECTED_CATEGORIES,
            ),
            dtype=np.int32,
        )

    return np.vstack(
        all_predictions
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print("=" * 60)
    print(
        "PHASE 8 TASK 3 - "
        "LEGALBERT TEST EVALUATION"
    )
    print("=" * 60)

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    if torch.cuda.is_available():

        device = torch.device(
            "cuda"
        )

        print(
            "CUDA available: True"
        )

        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    else:

        device = torch.device(
            "cpu"
        )

        print(
            "CUDA available: False"
        )

        print(
            "GPU: CPU-only environment"
        )

    # --------------------------------------------------------
    # Load artifacts
    # --------------------------------------------------------

    print()
    print(
        "LOADING BENCHMARK ARTIFACTS"
    )

    benchmark = load_json(
        BENCHMARK_SPLITS_PATH
    )

    cuad = load_json(
        CUAD_PARSED_PATH
    )

    print(
        "benchmark_splits.json: PASS"
    )

    print(
        "cuad_parsed.json: PASS"
    )

    # --------------------------------------------------------
    # Test split
    # --------------------------------------------------------

    test_split = benchmark[
        "splits"
    ][
        "test"
    ]

    test_document_ids = (
        extract_document_ids(
            test_split
        )
    )

    print(
        "Test documents:",
        len(test_document_ids),
    )

    # --------------------------------------------------------
    # Paragraph map
    # --------------------------------------------------------

    paragraph_map = (
        build_paragraph_map(
            cuad
        )
    )

    print(
        "Paragraph map entries:",
        len(paragraph_map),
    )

    # --------------------------------------------------------
    # Categories
    # --------------------------------------------------------

    cuad_categories = (
        extract_cuad_categories(
            cuad
        )
    )

    print(
        "CUAD categories:",
        len(cuad_categories),
    )

    if len(cuad_categories) != EXPECTED_CATEGORIES:
        raise ValueError(
            "Expected 41 CUAD categories, "
            f"found {len(cuad_categories)}."
        )

    # --------------------------------------------------------
    # Model label ordering
    # --------------------------------------------------------

    model_categories = (
        load_model_label_classes()
    )

    print(
        "Model label classes:",
        len(model_categories),
    )

    if model_categories != cuad_categories:

        missing_from_model = sorted(
            set(cuad_categories)
            - set(model_categories)
        )

        missing_from_cuad = sorted(
            set(model_categories)
            - set(cuad_categories)
        )

        raise ValueError(
            "Model/CUAD label mismatch.\n"
            f"Missing from model: "
            f"{missing_from_model}\n"
            f"Missing from CUAD: "
            f"{missing_from_cuad}"
        )

    print(
        "Model/CUAD label alignment: PASS"
    )

    # --------------------------------------------------------
    # Build test dataset
    # --------------------------------------------------------

    (
        test_texts,
        test_label_sets,
        test_locations,
    ) = build_test_dataset(
        test_split,
        paragraph_map,
    )

    print(
        "Test examples:",
        len(test_texts),
    )

    if len(test_texts) == 0:
        raise ValueError(
            "Test dataset construction produced "
            "zero examples."
        )

    # --------------------------------------------------------
    # Label matrix
    # --------------------------------------------------------

    test_labels = build_label_matrix(
        test_label_sets,
        model_categories,
    )

    print(
        "Test label matrix:",
        test_labels.shape,
    )

    # --------------------------------------------------------
    # Load tokenizer
    # --------------------------------------------------------

    print()
    print(
        "LOADING LEGALBERT TOKENIZER"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODELS_DIR
    )

    print(
        "Tokenizer loading: PASS"
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print()
    print(
        "LOADING FINE-TUNED LEGALBERT"
    )

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            MODELS_DIR
        )
    )

    model.to(device)

    print(
        "Model loading: PASS"
    )

    print(
        "Model labels:",
        model.config.num_labels,
    )

    if model.config.num_labels != EXPECTED_CATEGORIES:
        raise ValueError(
            "Unexpected model output dimension."
        )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    print()
    print(
        "RUNNING TEST PREDICTIONS"
    )

    prediction_matrix = predict(
        model,
        tokenizer,
        test_texts,
        device,
    )

    print(
        "Prediction matrix:",
        prediction_matrix.shape,
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    precision_macro, recall_macro, f1_macro, _ = (
        precision_recall_fscore_support(
            test_labels,
            prediction_matrix,
            average="macro",
            zero_division=0,
        )
    )

    precision_per_class, recall_per_class, f1_per_class, support_per_class = (
        precision_recall_fscore_support(
            test_labels,
            prediction_matrix,
            average=None,
            zero_division=0,
        )
    )

    print()
    print(
        "=" * 60
    )
    print(
        "FINAL TEST METRICS"
    )
    print(
        "=" * 60
    )

    print(
        f"Test Precision: {precision_macro:.6f}"
    )

    print(
        f"Test Recall:    {recall_macro:.6f}"
    )

    print(
        f"Test Macro-F1:  {f1_macro:.6f}"
    )

    # --------------------------------------------------------
    # Per-category metrics
    # --------------------------------------------------------

    per_category = []

    for index, category in enumerate(
        model_categories
    ):

        per_category.append(
            {
                "category": category,
                "precision": float(
                    precision_per_class[index]
                ),
                "recall": float(
                    recall_per_class[index]
                ),
                "f1": float(
                    f1_per_class[index]
                ),
                "support": int(
                    support_per_class[index]
                ),
            }
        )

    # --------------------------------------------------------
    # Save metrics
    # --------------------------------------------------------

    metrics = {
        "schema_version": "phase8-task3-v1",
        "task": (
            "LegalBERT test evaluation "
            "on CUAD clause categories"
        ),
        "evaluation_type": (
            "CUAD clause-classification "
            "performance"
        ),
        "risk_taxonomy_status": (
            "not_evaluated"
        ),
        "model": MODEL_NAME,
        "model_directory": str(
            MODELS_DIR
        ),
        "dataset": "CUAD",
        "test_documents": len(
            test_document_ids
        ),
        "test_examples": len(
            test_texts
        ),
        "categories": len(
            model_categories
        ),
        "threshold": THRESHOLD,
        "max_sequence_length": MAX_LENGTH,
        "precision_macro": float(
            precision_macro
        ),
        "recall_macro": float(
            recall_macro
        ),
        "macro_f1": float(
            f1_macro
        ),
        "per_category": per_category,
    }

    save_json(
        METRICS_PATH,
        metrics,
    )

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    prediction_records = []

    for index, location in enumerate(
        test_locations
    ):

        predicted_categories = [
            model_categories[
                category_index
            ]
            for category_index
            in np.where(
                prediction_matrix[index]
                == 1
            )[0]
        ]

        true_categories = [
            model_categories[
                category_index
            ]
            for category_index
            in np.where(
                test_labels[index]
                == 1
            )[0]
        ]

        prediction_records.append(
            {
                "document_id": location[0],
                "paragraph_index": location[1],
                "true_categories": true_categories,
                "predicted_categories": predicted_categories,
            }
        )

    save_json(
        PREDICTIONS_PATH,
        prediction_records,
    )

    # --------------------------------------------------------
    # Completion
    # --------------------------------------------------------

    print()
    print(
        "ARTIFACTS"
    )

    print(
        "Metrics:",
        METRICS_PATH,
    )

    print(
        "Predictions:",
        PREDICTIONS_PATH,
    )

    print()
    print(
        "=" * 60
    )

    print(
        "PHASE 8 TASK 3 - "
        "EVALUATION COMPLETE"
    )

    print(
        "=" * 60
    )


if __name__ == "__main__":
    main()