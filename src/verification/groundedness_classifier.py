"""Groundedness classification for EGLR Phase 11 Task 2."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


class Groundedness(str, Enum):
    """Claim groundedness states defined by EGLR."""

    SUPPORTED = "Supported"
    PARTIALLY_SUPPORTED = "Partially Supported"
    UNSUPPORTED = "Unsupported"
    UNVERIFIABLE = "Unverifiable"


@dataclass(frozen=True)
class GroundednessResult:
    """Machine-readable groundedness classification."""

    groundedness: Groundedness
    reason: str
    max_entailment_score: float
    max_contradiction_score: float
    max_neutral_score: float
    evidence_count: int
    supporting_evidence_count: int
    contradictory_evidence_count: int

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        result = asdict(self)
        result["groundedness"] = self.groundedness.value
        return result


class GroundednessClassifier:
    """
    Classify a claim using NLI results from cited evidence.

    Task 2 consumes NLI outputs produced by Phase 11 Task 1.
    It does not perform NLI inference itself.
    """

    def __init__(
        self,
        entailment_threshold: float = 0.50,
        contradiction_threshold: float = 0.50,
    ) -> None:
        if not 0.0 <= entailment_threshold <= 1.0:
            raise ValueError(
                "Entailment threshold must be between 0 and 1."
            )

        if not 0.0 <= contradiction_threshold <= 1.0:
            raise ValueError(
                "Contradiction threshold must be between 0 and 1."
            )

        self.entailment_threshold = entailment_threshold
        self.contradiction_threshold = contradiction_threshold

    @staticmethod
    def _score(
        result: dict[str, Any],
        key: str,
    ) -> float:
        """Read and validate an NLI probability."""
        value = float(result.get(key, 0.0))

        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"NLI score '{key}' must be between 0 and 1."
            )

        return value

    def classify(
        self,
        nli_results: list[dict[str, Any]],
    ) -> GroundednessResult:
        """
        Classify groundedness from NLI results.

        Each result represents one evidence-premise / claim-hypothesis
        comparison.

        Decision policy:

        1. No evidence -> Unverifiable.
        2. Strong entailment + no strong contradiction -> Supported.
        3. Strong entailment + strong contradiction -> Partially Supported.
        4. Strong contradiction + no strong entailment -> Unsupported.
        5. Otherwise -> Unverifiable.
        """
        if not isinstance(nli_results, list):
            raise TypeError("NLI results must be a list.")

        if not nli_results:
            return GroundednessResult(
                groundedness=Groundedness.UNVERIFIABLE,
                reason="No evidence was available for verification.",
                max_entailment_score=0.0,
                max_contradiction_score=0.0,
                max_neutral_score=0.0,
                evidence_count=0,
                supporting_evidence_count=0,
                contradictory_evidence_count=0,
            )

        # A single cited passage can now contain several overlapping NLI
        # windows. Reduce each passage to its strongest signal per class so
        # passage counts remain meaningful while no relevant window is lost.
        passage_scores: list[tuple[float, float, float]] = []
        for result in nli_results:
            windows = result.get("window_results")
            comparisons = (
                windows
                if isinstance(windows, list) and windows
                else [result]
            )
            passage_scores.append(
                (
                    max(
                        self._score(item, "entailment_score")
                        for item in comparisons
                    ),
                    max(
                        self._score(item, "contradiction_score")
                        for item in comparisons
                    ),
                    max(
                        self._score(item, "neutral_score")
                        for item in comparisons
                    ),
                )
            )

        entailment_scores = [scores[0] for scores in passage_scores]
        contradiction_scores = [scores[1] for scores in passage_scores]
        neutral_scores = [scores[2] for scores in passage_scores]

        max_entailment = max(entailment_scores)
        max_contradiction = max(contradiction_scores)
        max_neutral = max(neutral_scores)

        supporting_count = sum(
            score >= self.entailment_threshold
            for score in entailment_scores
        )

        contradictory_count = sum(
            score >= self.contradiction_threshold
            for score in contradiction_scores
        )

        strong_entailment = (
            max_entailment >= self.entailment_threshold
        )

        strong_contradiction = (
            max_contradiction >= self.contradiction_threshold
        )

        if strong_entailment and strong_contradiction:
            groundedness = Groundedness.PARTIALLY_SUPPORTED
            reason = (
                "At least one evidence comparison strongly supports "
                "the claim while another strongly contradicts it."
            )

        elif strong_entailment:
            groundedness = Groundedness.SUPPORTED
            reason = (
                "At least one cited evidence comparison strongly "
                "entails the claim and no strong contradiction was found."
            )

        elif strong_contradiction:
            groundedness = Groundedness.UNSUPPORTED
            reason = (
                "The available cited evidence contains strong "
                "contradiction and no strong entailment."
            )

        else:
            groundedness = Groundedness.UNVERIFIABLE
            reason = (
                "The available evidence did not provide strong "
                "entailment or contradiction."
            )

        return GroundednessResult(
            groundedness=groundedness,
            reason=reason,
            max_entailment_score=max_entailment,
            max_contradiction_score=max_contradiction,
            max_neutral_score=max_neutral,
            evidence_count=len(nli_results),
            supporting_evidence_count=supporting_count,
            contradictory_evidence_count=contradictory_count,
        )

    def classify_claim(
        self,
        nli_results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Return a JSON-serializable groundedness result."""
        return self.classify(nli_results).as_dict()
