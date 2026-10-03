from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BENCHMARK_SPLITS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "benchmark_splits.json"
)

CUAD_PARSED_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "cuad_parsed.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "phase8_tfidf_logreg"
)

MODEL_PATH = MODEL_DIR / "classifier.joblib"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.joblib"
LABELS_PATH = MODEL_DIR / "label_binarizer.joblib"

METRICS_PATH = (
    OUTPUT_DIR
    / "phase8_task1_tfidf_logreg_metrics.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_SEED = 42

TFIDF_MAX_FEATURES = 50000
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2
TFIDF_SUBLINEAR_TF = True

LOGREG_MAX_ITER = 2000

EXPECTED_DOCUMENTS = {
    "train": 357,
    "validation": 76,
    "test": 77,
}

EXPECTED_CATEGORIES = 41


# ============================================================
# RANDOMNESS
# ============================================================

def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


# ============================================================
# JSON
# ============================================================

def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def save_json(
    data: dict[str, Any],
    path: Path,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )


# ============================================================
# TEXT
# ============================================================

def normalize_text(
    text: Any,
) -> str:

    if not isinstance(text, str):
        return ""

    return " ".join(
        text.split()
    ).strip()


# ============================================================
# DATA STRUCTURE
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

    for contract in contracts:

        document_id = contract.get(
            "contract_id"
        )

        if not isinstance(
            document_id,
            str,
        ):
            continue

        for paragraph in contract.get(
            "paragraphs",
            [],
        ):

            paragraph_index = paragraph.get(
                "paragraph_index"
            )

            context = normalize_text(
                paragraph.get("context", "")
            )

            if paragraph_index is None:
                continue

            if not context:
                continue

            key = (
                document_id,
                int(paragraph_index),
            )

            paragraph_map[key] = context

    return paragraph_map


def build_question_answer_map(
    split_data: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:

    """
    question_id ->
        valid CUAD answer locations.

    Each answer location contains:
        document_id
        paragraph_index
        answer text
    """

    answer_map: dict[
        str,
        list[dict[str, Any]],
    ] = {}

    for answer in split_data.get(
        "ground_truth_answers",
        [],
    ):

        if not isinstance(
            answer,
            dict,
        ):
            continue

        if answer.get(
            "answer_status"
        ) != "valid":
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

        if not all(
            [
                isinstance(
                    question_id,
                    str,
                ),
                isinstance(
                    document_id,
                    str,
                ),
                paragraph_index is not None,
            ]
        ):
            continue

        record = {
            "document_id": document_id,
            "paragraph_index": int(
                paragraph_index
            ),
            "text": normalize_text(
                answer.get("text", "")
            ),
        }

        answer_map.setdefault(
            question_id,
            [],
        ).append(record)

    return answer_map


# ============================================================
# LABEL CONSTRUCTION
# ============================================================

def build_paragraph_labels(
    split_data: dict[str, Any],
    paragraph_map: dict[tuple[str, int], str],
) -> dict[
    tuple[str, int],
    set[str],
]:

    """
    Convert CUAD clause-span annotations into
    paragraph-level multi-label annotations.

    clause_span.question_id
        ->
    ground_truth_answers.question_id
        ->
    document_id + paragraph_index
        ->
    paragraph label
    """

    answer_map = build_question_answer_map(
        split_data
    )

    paragraph_labels: dict[
        tuple[str, int],
        set[str],
    ] = {}

    clause_spans = split_data.get(
        "clause_spans",
        [],
    )

    for clause_span in clause_spans:

        if not isinstance(
            clause_span,
            dict,
        ):
            continue

        if clause_span.get(
            "span_status"
        ) != "has_answer":
            continue

        clause_type = clause_span.get(
            "clause_type"
        )

        question_id = clause_span.get(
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

        answers = answer_map.get(
            question_id,
            [],
        )

        for answer in answers:

            document_id = answer[
                "document_id"
            ]

            paragraph_index = answer[
                "paragraph_index"
            ]

            key = (
                document_id,
                paragraph_index,
            )

            if key not in paragraph_map:
                continue

            paragraph_labels.setdefault(
                key,
                set(),
            ).add(
                clause_type
            )

    return paragraph_labels


def build_split_dataset(
    split_data: dict[str, Any],
    paragraph_map: dict[tuple[str, int], str],
) -> tuple[
    list[str],
    list[set[str]],
]:

    raw_documents = split_data.get(
        "documents",
        []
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
                document_ids.add(
                    document_id
                )

    if not document_ids:
        raise ValueError(
            "No document IDs could be extracted "
            "from split['documents']."
        )

    paragraph_labels = build_paragraph_labels(
        split_data,
        paragraph_map,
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
    benchmark: dict[str, Any],
) -> list[str]:

    categories: set[str] = set()

    for split_name in [
        "train",
        "validation",
        "test",
    ]:

        split_data = benchmark[
            "splits"
        ][split_name]

        for clause_span in split_data.get(
            "clause_spans",
            [],
        ):

            if not isinstance(
                clause_span,
                dict,
            ):
                continue

            clause_type = clause_span.get(
                "clause_type"
            )

            if isinstance(
                clause_type,
                str,
            ):
                categories.add(
                    clause_type
                )

    return sorted(categories)


# ============================================================
# METRICS
# ============================================================

def evaluate_split(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_binarizer: MultiLabelBinarizer,
) -> dict[str, Any]:

    precision_macro = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    recall_macro = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    f1_macro = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    report = classification_report(
        y_true,
        y_pred,
        target_names=(
            label_binarizer.classes_
        ),
        output_dict=True,
        zero_division=0,
    )

    return {
        "precision_macro": float(
            precision_macro
        ),
        "recall_macro": float(
            recall_macro
        ),
        "macro_f1": float(
            f1_macro
        ),
        "per_category": report,
    }


# ============================================================
# SELF TEST
# ============================================================

def run_self_test() -> None:

    print()
    print(
        "PHASE 8 TASK 1 - TF-IDF + "
        "LOGISTIC REGRESSION SELF-TEST"
    )
    print(
        "=========================================="
    )

    benchmark = load_json(
        BENCHMARK_SPLITS_PATH
    )

    cuad_data = load_json(
        CUAD_PARSED_PATH
    )

    splits = benchmark.get(
        "splits"
    )

    if not isinstance(
        splits,
        dict,
    ):
        raise ValueError(
            "Benchmark splits structure invalid."
        )

    print(
        "Validation - benchmark structure: PASS"
    )

    paragraph_map = build_paragraph_map(
        cuad_data
    )

    if not paragraph_map:
        raise ValueError(
            "No paragraphs found."
        )

    print(
        f"Validation - paragraph map: PASS "
        f"({len(paragraph_map)} paragraphs)"
    )

    categories = discover_categories(
        benchmark
    )

    print(
        f"Discovered CUAD categories: "
        f"{len(categories)}"
    )

    if len(categories) != EXPECTED_CATEGORIES:
        raise ValueError(
            "Expected 41 CUAD categories, "
            f"found {len(categories)}."
        )

    print(
        "Validation - 41 CUAD categories: PASS"
    )

    for split_name, expected_count in (
        EXPECTED_DOCUMENTS.items()
    ):

        documents = splits[
            split_name
        ].get(
            "documents",
            [],
        )

        if len(documents) != expected_count:
            raise ValueError(
                f"{split_name} document count "
                f"expected {expected_count}, "
                f"found {len(documents)}."
            )

        print(
            f"Validation - {split_name} "
            f"documents: PASS ({len(documents)})"
        )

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

    if not train_texts:
        raise ValueError(
            "No training examples created."
        )

    print(
        f"Training paragraphs: "
        f"{len(train_texts)}"
    )

    print(
        f"Validation paragraphs: "
        f"{len(validation_texts)}"
    )

    print(
        f"Test paragraphs: "
        f"{len(test_texts)}"
    )

    print(
        "Validation - dataset construction: PASS"
    )

    print()
    print(
        "PHASE 8 TASK 1 SELF-TEST: PASS"
    )


# ============================================================
# FULL TRAINING
# ============================================================

def run_training() -> None:

    set_seed()

    print()
    print(
        "PHASE 8 TASK 1 - TF-IDF + "
        "LOGISTIC REGRESSION BASELINE"
    )
    print(
        "=========================================="
    )

    benchmark = load_json(
        BENCHMARK_SPLITS_PATH
    )

    cuad_data = load_json(
        CUAD_PARSED_PATH
    )

    splits = benchmark[
        "splits"
    ]

    # --------------------------------------------------------
    # Paragraph corpus
    # --------------------------------------------------------

    paragraph_map = build_paragraph_map(
        cuad_data
    )

    print(
        f"Total source paragraphs: "
        f"{len(paragraph_map)}"
    )

    # --------------------------------------------------------
    # Categories
    # --------------------------------------------------------

    categories = discover_categories(
        benchmark
    )

    if len(categories) != EXPECTED_CATEGORIES:
        raise ValueError(
            "Expected 41 CUAD categories, "
            f"found {len(categories)}."
        )

    print(
        f"CUAD categories: "
        f"{len(categories)}"
    )

    # --------------------------------------------------------
    # Build split datasets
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
        f"Train paragraphs: "
        f"{len(train_texts)}"
    )

    print(
        f"Validation paragraphs: "
        f"{len(validation_texts)}"
    )

    print(
        f"Test paragraphs: "
        f"{len(test_texts)}"
    )

    # --------------------------------------------------------
    # Multi-label binarization
    # --------------------------------------------------------

    label_binarizer = (
        MultiLabelBinarizer(
            classes=categories
        )
    )

    y_train = label_binarizer.fit_transform(
        train_labels
    )

    y_validation = (
        label_binarizer.transform(
            validation_labels
        )
    )

    y_test = (
        label_binarizer.transform(
            test_labels
        )
    )

    # --------------------------------------------------------
    # TF-IDF
    # --------------------------------------------------------

    print()
    print(
        "BUILDING TF-IDF FEATURES"
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        sublinear_tf=TFIDF_SUBLINEAR_TF,
        ngram_range=TFIDF_NGRAM_RANGE,
        min_df=TFIDF_MIN_DF,
        max_features=TFIDF_MAX_FEATURES,
        dtype=np.float32,
    )

    X_train = vectorizer.fit_transform(
        train_texts
    )

    X_validation = (
        vectorizer.transform(
            validation_texts
        )
    )

    X_test = vectorizer.transform(
        test_texts
    )

    print(
        f"TF-IDF vocabulary size: "
        f"{len(vectorizer.vocabulary_)}"
    )

    print(
        f"Training feature matrix: "
        f"{X_train.shape}"
    )

    # --------------------------------------------------------
    # Logistic Regression
    # --------------------------------------------------------

    print()
    print(
        "TRAINING LOGISTIC REGRESSION"
    )

    classifier = OneVsRestClassifier(
        LogisticRegression(
            max_iter=LOGREG_MAX_ITER,
            class_weight="balanced",
            solver="liblinear",
            random_state=RANDOM_SEED,
        )
    )

    classifier.fit(
        X_train,
        y_train,
    )

    print(
        "Training: PASS"
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    print()
    print(
        "VALIDATION EVALUATION"
    )

    validation_predictions = (
        classifier.predict(
            X_validation
        )
    )

    validation_metrics = evaluate_split(
        y_validation,
        validation_predictions,
        label_binarizer,
    )

    print(
        f"Validation Precision: "
        f"{validation_metrics['precision_macro']:.6f}"
    )

    print(
        f"Validation Recall: "
        f"{validation_metrics['recall_macro']:.6f}"
    )

    print(
        f"Validation Macro-F1: "
        f"{validation_metrics['macro_f1']:.6f}"
    )

    # --------------------------------------------------------
    # Test
    # --------------------------------------------------------

    print()
    print(
        "TEST EVALUATION"
    )

    test_predictions = (
        classifier.predict(
            X_test
        )
    )

    test_metrics = evaluate_split(
        y_test,
        test_predictions,
        label_binarizer,
    )

    print(
        f"Test Precision: "
        f"{test_metrics['precision_macro']:.6f}"
    )

    print(
        f"Test Recall: "
        f"{test_metrics['recall_macro']:.6f}"
    )

    print(
        f"Test Macro-F1: "
        f"{test_metrics['macro_f1']:.6f}"
    )

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        classifier,
        MODEL_PATH,
    )

    joblib.dump(
        vectorizer,
        VECTORIZER_PATH,
    )

    joblib.dump(
        label_binarizer,
        LABELS_PATH,
    )

    # --------------------------------------------------------
    # Save metrics
    # --------------------------------------------------------

    metrics_output = {
        "schema_version": (
            "phase8-task1-tfidf-logreg-v1"
        ),
        "phase": 8,
        "task": 1,
        "task_name": (
            "TF-IDF + Logistic Regression "
            "CUAD classification baseline"
        ),
        "status": "PASS",
        "dataset": {
            "name": "CUAD",
            "document_counts": EXPECTED_DOCUMENTS,
            "category_count": len(categories),
            "categories": categories,
        },
        "examples": {
            "train_paragraphs": len(
                train_texts
            ),
            "validation_paragraphs": len(
                validation_texts
            ),
            "test_paragraphs": len(
                test_texts
            ),
        },
        "tfidf": {
            "max_features": TFIDF_MAX_FEATURES,
            "ngram_range": list(
                TFIDF_NGRAM_RANGE
            ),
            "min_df": TFIDF_MIN_DF,
            "sublinear_tf": TFIDF_SUBLINEAR_TF,
            "vocabulary_size": len(
                vectorizer.vocabulary_
            ),
        },
        "classifier": {
            "model": (
                "OneVsRestClassifier("
                "LogisticRegression)"
            ),
            "class_weight": "balanced",
            "solver": "liblinear",
            "max_iter": LOGREG_MAX_ITER,
            "random_seed": RANDOM_SEED,
        },
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "artifacts": {
            "classifier": str(
                MODEL_PATH
            ),
            "vectorizer": str(
                VECTORIZER_PATH
            ),
            "label_binarizer": str(
                LABELS_PATH
            ),
        },
    }

    save_json(
        metrics_output,
        METRICS_PATH,
    )

    print()
    print(
        "ARTIFACTS"
    )
    print(
        f"Classifier: {MODEL_PATH}"
    )
    print(
        f"TF-IDF vectorizer: "
        f"{VECTORIZER_PATH}"
    )
    print(
        f"Label binarizer: "
        f"{LABELS_PATH}"
    )
    print(
        f"Metrics: {METRICS_PATH}"
    )

    print()
    print(
        "PHASE 8 TASK 1: COMPLETE"
    )


# ============================================================
# CLI
# ============================================================

def main(argv=None) -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Phase 8 Task 1 - "
            "TF-IDF + Logistic Regression "
            "CUAD classification baseline."
        )
    )

    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Validate dataset/schema only.",
    )

    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
    else:
        run_training()


if __name__ == "__main__":
    main()