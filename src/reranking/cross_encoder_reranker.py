from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs"

TASK_NAME = "Phase 7 Task 1 - Cross-Encoder Scoring"


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _validate_query(query: str) -> None:
    if not isinstance(query, str):
        raise TypeError("Query must be a string.")

    if not query.strip():
        raise ValueError("Query cannot be empty.")


def _validate_clause(clause: str) -> None:
    if not isinstance(clause, str):
        raise TypeError("Clause must be a string.")

    if not clause.strip():
        raise ValueError("Clause cannot be empty.")


def _validate_pairs(
    pairs: Sequence[Tuple[str, str]],
) -> None:
    if not isinstance(pairs, Sequence):
        raise TypeError("Pairs must be a sequence.")

    if len(pairs) == 0:
        raise ValueError("At least one query-clause pair is required.")

    for index, pair in enumerate(pairs):
        if not isinstance(pair, (tuple, list)):
            raise TypeError(
                f"Pair {index} must be a tuple/list of "
                "(query, clause)."
            )

        if len(pair) != 2:
            raise ValueError(
                f"Pair {index} must contain exactly two elements."
            )

        query, clause = pair

        _validate_query(query)
        _validate_clause(clause)


# ---------------------------------------------------------------------------
# Cross-Encoder
# ---------------------------------------------------------------------------

class CrossEncoderReranker:
    """
    PyTorch cross-encoder for joint query-clause scoring.

    Each input pair is represented by the transformer tokenizer as:

        [CLS] Query [SEP] Clause [SEP]

    The model returns one relevance score for each pair.
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        device: str | None = None,
        max_length: int = 512,
    ) -> None:
        if max_length <= 0:
            raise ValueError("max_length must be greater than zero.")

        self.model_name = model_name
        self.max_length = max_length

        # Device selection
        if device is None:
            self.device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )
        else:
            device = device.lower()

            if device not in {"cpu", "cuda"}:
                raise ValueError(
                    "device must be either 'cpu', 'cuda', or None."
                )

            if device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA was requested but is not available."
                )

            self.device = device

        print("CROSS-ENCODER MODEL")
        print("--------------------")
        print(f"Model:  {self.model_name}")
        print(f"Device: {self.device}")
        print(f"Max length: {self.max_length}")

        print("\nLOADING TOKENIZER")
        print("-----------------")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        print("Tokenizer loading: PASS")

        print("\nLOADING CROSS-ENCODER")
        print("---------------------")

        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name
        )

        self.model.to(self.device)
        self.model.eval()

        print("Model loading: PASS")

        # Cross-encoder scoring model should normally expose one score.
        num_labels = getattr(
            self.model.config,
            "num_labels",
            None,
        )

        if num_labels is not None and num_labels != 1:
            raise ValueError(
                "Expected a single-label cross-encoder scoring model, "
                f"but model reports num_labels={num_labels}."
            )

        self.num_labels = num_labels

    # -----------------------------------------------------------------------
    # Pair preparation
    # -----------------------------------------------------------------------

    def tokenize_pairs(
        self,
        pairs: Sequence[Tuple[str, str]],
    ) -> Dict[str, torch.Tensor]:
        """
        Tokenize query-clause pairs jointly.

        The tokenizer creates the model's pair representation corresponding
        to:

            [CLS] Query [SEP] Clause [SEP]
        """

        _validate_pairs(pairs)

        queries = [pair[0] for pair in pairs]
        clauses = [pair[1] for pair in pairs]

        encoded = self.tokenizer(
            queries,
            clauses,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        return encoded

    # -----------------------------------------------------------------------
    # Scoring
    # -----------------------------------------------------------------------

    @torch.inference_mode()
    def score_pairs(
        self,
        pairs: Sequence[Tuple[str, str]],
        batch_size: int = 16,
    ) -> List[float]:
        """
        Score query-clause pairs.

        Returns:
            One relevance score per input pair, preserving input order.
        """

        _validate_pairs(pairs)

        if batch_size <= 0:
            raise ValueError(
                "batch_size must be greater than zero."
            )

        all_scores: List[float] = []

        for start in range(0, len(pairs), batch_size):
            batch_pairs = pairs[start:start + batch_size]

            encoded = self.tokenize_pairs(batch_pairs)

            encoded = {
                key: value.to(self.device)
                for key, value in encoded.items()
            }

            outputs = self.model(**encoded)

            logits = outputs.logits

            if logits.ndim == 1:
                scores = logits
            elif logits.ndim == 2 and logits.shape[1] == 1:
                scores = logits[:, 0]
            else:
                raise RuntimeError(
                    "Unexpected model output shape: "
                    f"{tuple(logits.shape)}"
                )

            batch_scores = scores.detach().cpu().tolist()

            for score in batch_scores:
                score = float(score)

                if not math.isfinite(score):
                    raise RuntimeError(
                        "Cross-encoder produced a non-finite score."
                    )

                all_scores.append(score)

        if len(all_scores) != len(pairs):
            raise RuntimeError(
                "Score count does not match input pair count."
            )

        return all_scores

    # -----------------------------------------------------------------------
    # Structured scoring
    # -----------------------------------------------------------------------

    def score_candidates(
        self,
        query: str,
        candidates: Sequence[Dict[str, Any]],
        batch_size: int = 16,
    ) -> List[Dict[str, Any]]:
        """
        Score candidate chunks for one query.

        Expected candidate fields:
            chunk_id
            text

        Additional fields are preserved.

        This method ONLY scores candidates.
        It does not perform top-k selection or reranking yet.
        """

        _validate_query(query)

        if not isinstance(candidates, Sequence):
            raise TypeError(
                "candidates must be a sequence."
            )

        if len(candidates) == 0:
            raise ValueError(
                "At least one candidate is required."
            )

        pairs: List[Tuple[str, str]] = []

        for index, candidate in enumerate(candidates):
            if not isinstance(candidate, dict):
                raise TypeError(
                    f"Candidate {index} must be a dictionary."
                )

            if "chunk_id" not in candidate:
                raise ValueError(
                    f"Candidate {index} is missing 'chunk_id'."
                )

            if "text" not in candidate:
                raise ValueError(
                    f"Candidate {index} is missing 'text'."
                )

            chunk_id = candidate["chunk_id"]
            text = candidate["text"]

            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError(
                    f"Candidate {index} has an invalid chunk_id."
                )

            _validate_clause(text)

            pairs.append((query, text))

        scores = self.score_pairs(
            pairs,
            batch_size=batch_size,
        )

        results: List[Dict[str, Any]] = []

        for candidate, score in zip(candidates, scores):
            result = dict(candidate)

            result["cross_encoder_score"] = score
            result["cross_encoder_model"] = self.model_name

            results.append(result)

        return results


# ---------------------------------------------------------------------------
# Task 1 self-test
# ---------------------------------------------------------------------------

def run_self_test() -> None:
    print()
    print("PHASE 7 TASK 1 - SELF TEST")
    print("==========================")

    # ---------------------------------------------------------------
    # Validation 1 - model initialization
    # ---------------------------------------------------------------

    reranker = CrossEncoderReranker(
        model_name=MODEL_NAME,
        device="cpu",
    )

    print("Validation 1 - model initialization: PASS")

    # ---------------------------------------------------------------
    # Validation 2 - joint query-clause tokenization
    # ---------------------------------------------------------------

    query = (
        "What happens to confidential information after termination "
        "of the agreement?"
    )

    clause = (
        "Upon termination, each party shall return or destroy all "
        "confidential information received from the other party."
    )

    encoded = reranker.tokenize_pairs(
        [(query, clause)]
    )

    required_keys = {
        "input_ids",
        "attention_mask",
    }

    if not required_keys.issubset(encoded.keys()):
        raise AssertionError(
            "Tokenizer output is missing required fields."
        )

    input_ids = encoded["input_ids"]

    if input_ids.ndim != 2:
        raise AssertionError(
            "Expected 2D input_ids tensor."
        )

    if input_ids.shape[0] != 1:
        raise AssertionError(
            "Expected exactly one encoded pair."
        )

    print(
        "Validation 2 - joint query-clause representation: PASS"
    )

    # ---------------------------------------------------------------
    # Validation 3 - scoring
    # ---------------------------------------------------------------

    scores = reranker.score_pairs(
        [(query, clause)]
    )

    if len(scores) != 1:
        raise AssertionError(
            "Expected exactly one score."
        )

    if not math.isfinite(scores[0]):
        raise AssertionError(
            "Score must be finite."
        )

    print("Validation 3 - relevance scoring: PASS")

    # ---------------------------------------------------------------
    # Validation 4 - batch alignment
    # ---------------------------------------------------------------

    pairs = [
        (
            "What is the confidentiality obligation?",
            "The parties shall keep confidential information secret."
        ),
        (
            "What is the termination period?",
            "Either party may terminate this agreement with thirty days notice."
        ),
        (
            "Who owns the intellectual property?",
            "All intellectual property developed by the supplier remains "
            "the property of the supplier."
        ),
    ]

    batch_scores = reranker.score_pairs(
        pairs,
        batch_size=2,
    )

    if len(batch_scores) != len(pairs):
        raise AssertionError(
            "Number of scores does not match number of pairs."
        )

    if not all(
        math.isfinite(score)
        for score in batch_scores
    ):
        raise AssertionError(
            "All scores must be finite."
        )

    print("Validation 4 - batch score alignment: PASS")

    # ---------------------------------------------------------------
    # Validation 5 - deterministic inference
    # ---------------------------------------------------------------

    scores_again = reranker.score_pairs(
        pairs,
        batch_size=2,
    )

    if len(scores_again) != len(batch_scores):
        raise AssertionError(
            "Repeated inference changed score count."
        )

    max_difference = max(
        abs(a - b)
        for a, b in zip(
            batch_scores,
            scores_again,
        )
    )

    if max_difference > 1e-5:
        raise AssertionError(
            "Repeated CPU inference produced unexpectedly "
            f"different scores. Maximum difference: {max_difference}"
        )

    print("Validation 5 - deterministic inference: PASS")

    # ---------------------------------------------------------------
    # Validation 6 - candidate scoring alignment
    # ---------------------------------------------------------------

    candidates = [
        {
            "chunk_id": "test_chunk_001",
            "text": (
                "The parties shall maintain confidentiality "
                "during and after the agreement."
            ),
        },
        {
            "chunk_id": "test_chunk_002",
            "text": (
                "Either party may terminate the agreement "
                "upon thirty days written notice."
            ),
        },
    ]

    candidate_results = reranker.score_candidates(
        query=(
            "What are the confidentiality obligations "
            "of the parties?"
        ),
        candidates=candidates,
        batch_size=2,
    )

    if len(candidate_results) != len(candidates):
        raise AssertionError(
            "Candidate result count does not match input count."
        )

    for original, result in zip(
        candidates,
        candidate_results,
    ):
        if result["chunk_id"] != original["chunk_id"]:
            raise AssertionError(
                "Candidate order/ID alignment was not preserved."
            )

        if "cross_encoder_score" not in result:
            raise AssertionError(
                "Cross-encoder score is missing."
            )

    print(
        "Validation 6 - candidate score alignment: PASS"
    )

    print()
    print("======================================")
    print("PHASE 7 TASK 1 SELF-TEST: PASS")
    print("======================================")
    print()
    print(
        "Cross-encoder query-clause scoring is functioning correctly."
    )
    print(
        "Task 1 does not perform candidate selection or top-k reranking."
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 7 Task 1 - Cross-Encoder Reranking Engine"
        )
    )

    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run Task 1 validation tests.",
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=None,
        help="Inference device. Defaults to CUDA when available, "
             "otherwise CPU.",
    )

    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    print()
    print("PHASE 7 TASK 1 - CROSS-ENCODER SCORING")
    print("======================================")
    print()
    print(f"Model:  {MODEL_NAME}")

    device = (
        args.device
        if args.device is not None
        else (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
    )

    print(f"Device: {device}")
    print()

    reranker = CrossEncoderReranker(
        model_name=MODEL_NAME,
        device=device,
    )

    query = (
        "What happens to confidential information after "
        "termination of the agreement?"
    )

    candidates = [
        {
            "chunk_id": "demo_chunk_001",
            "text": (
                "Upon termination, each party shall return or "
                "destroy all confidential information received "
                "from the other party."
            ),
        },
        {
            "chunk_id": "demo_chunk_002",
            "text": (
                "Either party may terminate this Agreement by "
                "providing thirty days written notice."
            ),
        },
        {
            "chunk_id": "demo_chunk_003",
            "text": (
                "The supplier shall invoice the customer monthly "
                "for services provided under this Agreement."
            ),
        },
    ]

    print("SCORING DEMONSTRATION")
    print("---------------------")

    results = reranker.score_candidates(
        query=query,
        candidates=candidates,
        batch_size=3,
    )

    for result in results:
        print(
            f"{result['chunk_id']}: "
            f"score={result['cross_encoder_score']:.6f}"
        )

    print()
    print("Task 1 scoring completed.")
    print(
        "Note: candidates have NOT been sorted or reduced to top-5."
    )


if __name__ == "__main__":
    main()