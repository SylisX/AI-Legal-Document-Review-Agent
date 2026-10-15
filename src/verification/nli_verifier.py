"""NLI-based citation verification for EGLR Phase 11 Task 1."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


@dataclass(frozen=True)
class NLIResult:
    """NLI relationship between one evidence premise and one claim."""

    premise: str
    hypothesis: str
    label: str
    entailment_score: float
    contradiction_score: float
    neutral_score: float

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return asdict(self)


class NLIVerifier:
    """Run natural language inference between evidence and legal claims."""

    DEFAULT_MODEL = "FacebookAI/roberta-large-mnli"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        if device not in {"cpu", "cuda"}:
            raise ValueError(
                "Device must be either 'cpu' or 'cuda'."
            )

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is not available."
            )

        self.device = torch.device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                model_name
            )
        )

        self.model.to(self.device)
        self.model.eval()

        self.label_map = self._build_label_map()

    def _build_label_map(self) -> dict[int, str]:
        """Normalize the model's configured labels."""
        normalized: dict[int, str] = {}

        for index, label in self.model.config.id2label.items():
            normalized[int(index)] = str(label).upper()

        required = {
            "ENTAILMENT",
            "CONTRADICTION",
            "NEUTRAL",
        }

        if not required.issubset(set(normalized.values())):
            raise RuntimeError(
                "The loaded NLI model does not expose the expected "
                "ENTAILMENT, CONTRADICTION, and NEUTRAL labels. "
                f"Found: {normalized}"
            )

        return normalized

    @staticmethod
    def _label_key(label: str) -> str:
        """Normalize an NLI label for internal lookup."""
        return label.upper().strip()

    @torch.inference_mode()
    def predict(
        self,
        premise: str,
        hypothesis: str,
    ) -> NLIResult:
        """
        Predict the NLI relationship between evidence and claim.

        The cited evidence is the premise and the atomic legal claim
        is the hypothesis.
        """
        if not premise or not premise.strip():
            raise ValueError("Premise cannot be empty.")

        if not hypothesis or not hypothesis.strip():
            raise ValueError("Hypothesis cannot be empty.")

        encoded = self.tokenizer(
            premise.strip(),
            hypothesis.strip(),
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )

        encoded = {
            key: value.to(self.device)
            for key, value in encoded.items()
        }

        outputs = self.model(**encoded)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1,
        )[0]

        scores: dict[str, float] = {}

        for index, probability in enumerate(probabilities):
            label = self.label_map[index]
            scores[self._label_key(label)] = float(
                probability.detach().cpu().item()
            )

        label = max(
            scores,
            key=scores.get,
        )

        return NLIResult(
            premise=premise.strip(),
            hypothesis=hypothesis.strip(),
            label=label,
            entailment_score=scores["ENTAILMENT"],
            contradiction_score=scores["CONTRADICTION"],
            neutral_score=scores["NEUTRAL"],
        )

    def verify_pair(
        self,
        premise: str,
        hypothesis: str,
    ) -> dict[str, Any]:
        """Return one machine-readable NLI verification result."""
        return self.predict(
            premise=premise,
            hypothesis=hypothesis,
        ).as_dict()


def verify_evidence_claim_pair(
    premise: str,
    hypothesis: str,
    model_name: str = NLIVerifier.DEFAULT_MODEL,
    device: str | None = None,
) -> dict[str, Any]:
    """Convenience function for one evidence/claim NLI comparison."""
    verifier = NLIVerifier(
        model_name=model_name,
        device=device,
    )

    return verifier.verify_pair(
        premise=premise,
        hypothesis=hypothesis,
    )