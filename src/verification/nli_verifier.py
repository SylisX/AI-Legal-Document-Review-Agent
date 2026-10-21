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
        self.max_length = 512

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
            max_length=self.max_length,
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
        """Return a machine-readable result for one evidence passage."""
        return self.verify_passages([premise], hypothesis)

    def verify_passages(
        self,
        premises: list[str],
        hypothesis: str,
    ) -> dict[str, Any]:
        """Compare a claim with overlapping windows from cited passages.

        Long legal passages can exceed the model's input limit. Scoring
        overlapping windows lets the classifier see relevant text that would
        otherwise be silently truncated. Multiple premises can be supplied
        when a validated clause and its surrounding passage both matter. The
        top-level scores come from the window with the strongest entailment
        or contradiction signal; ``window_results`` retains every individual
        comparison for groundedness aggregation and inspection.
        """
        if not premises:
            raise ValueError("At least one premise is required.")

        results: list[dict[str, Any]] = []
        for premise in premises:
            windows = self._premise_windows(premise, hypothesis)
            results.extend(
                self.predict(window, hypothesis).as_dict()
                for window in windows
            )

        best = max(
            results,
            key=lambda result: max(
                result["entailment_score"],
                result["contradiction_score"],
            ),
        )
        return {
            **best,
            "window_count": len(results),
            "window_results": results,
        }

    def _premise_windows(
        self,
        premise: str,
        hypothesis: str,
        *,
        overlap_tokens: int = 64,
    ) -> list[str]:
        """Split a long premise into overlapping, source-preserving windows."""
        if not premise or not premise.strip():
            raise ValueError("Premise cannot be empty.")
        if not hypothesis or not hypothesis.strip():
            raise ValueError("Hypothesis cannot be empty.")

        premise = premise.strip()
        hypothesis_token_count = len(
            self.tokenizer.encode(
                hypothesis.strip(),
                add_special_tokens=False,
            )
        )
        special_tokens = self.tokenizer.num_special_tokens_to_add(pair=True)
        premise_budget = (
            self.max_length - hypothesis_token_count - special_tokens
        )
        if premise_budget < 1:
            # Preserve the old truncation fallback for unusually long claims.
            return [premise]

        try:
            encoded = self.tokenizer(
                premise,
                add_special_tokens=False,
                return_offsets_mapping=True,
                truncation=False,
            )
            offsets = encoded["offset_mapping"]
        except (NotImplementedError, TypeError, ValueError):
            # Slow tokenizers do not expose character offsets. Decoding token
            # slices is still preferable to truncating the entire passage.
            token_ids = self.tokenizer.encode(
                premise,
                add_special_tokens=False,
            )
            offsets = None

        # Keep premises focused even when they technically fit within the
        # model limit. Long legal passages often contain several unrelated
        # insurance requirements; smaller overlapping windows let the model
        # assess each nearby clause without unrelated text dominating it.
        window_size = min(premise_budget, 128)
        if offsets is not None and len(offsets) <= window_size:
            return [premise]

        overlap_tokens = min(overlap_tokens, 32)
        step = max(1, window_size - min(overlap_tokens, window_size - 1))
        windows: list[str] = []

        if offsets is not None:
            token_count = len(offsets)
            for start in range(0, token_count, step):
                end = min(start + window_size, token_count)
                char_start = offsets[start][0]
                char_end = offsets[end - 1][1]
                window = premise[char_start:char_end].strip()
                if window:
                    windows.append(window)
                if end == token_count:
                    break
        else:
            token_count = len(token_ids)
            for start in range(0, token_count, step):
                end = min(start + window_size, token_count)
                window = self.tokenizer.decode(
                    token_ids[start:end],
                    skip_special_tokens=True,
                ).strip()
                if window:
                    windows.append(window)
                if end == token_count:
                    break

        return windows or [premise]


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
