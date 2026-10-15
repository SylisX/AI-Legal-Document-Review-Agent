"""Defensive pipeline errors and input-size checks for Phase 13 Task 2."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any


# Conservative character-based estimate; this is not provider tokenization.
MAX_ESTIMATED_INPUT_TOKENS = 24_000

MessageBuilder = Callable[
    [str, list[dict[str, Any]]],
    list[dict[str, str]],
]


class PipelineFailure(RuntimeError):
    """A controlled pipeline failure with a readable category."""

    def __init__(self, category: str, message: str) -> None:
        super().__init__(message)
        self.category = category
        self.message = message


def estimate_input_tokens(messages: list[dict[str, str]]) -> int:
    """Estimate prompt tokens from message character counts."""
    character_count = sum(len(message["content"]) for message in messages)
    return (character_count + 2) // 3


def fit_evidence_to_budget(
    question: str,
    evidence: list[dict[str, Any]],
    build_messages: MessageBuilder,
    *,
    max_input_tokens: int = MAX_ESTIMATED_INPUT_TOKENS,
) -> tuple[list[dict[str, Any]], int]:
    """Remove lowest-ranked evidence until the estimated prompt fits.

    Evidence must be ordered highest-to-lowest by rank. Source text is
    never truncated.
    """
    if max_input_tokens < 1:
        raise ValueError("max_input_tokens must be positive.")

    if not evidence:
        raise PipelineFailure(
            "EMPTY_RETRIEVAL",
            "No evidence is available for generation.",
        )

    selected = list(evidence)

    while selected:
        estimate = estimate_input_tokens(
            build_messages(question, selected)
        )
        if estimate <= max_input_tokens:
            return selected, estimate

        selected.pop()

    raise PipelineFailure(
        "TOKEN_OVERFLOW",
        "The prompt exceeds the input budget even with the highest-ranked "
        "evidence chunk. No API request was made.",
    )


def classify_api_failure(error: Exception) -> PipelineFailure:
    """Convert provider errors into controlled pipeline failures."""
    detail = str(error)
    lowered = detail.lower()

    overflow_markers = (
        "context length",
        "maximum context",
        "input token",
        "prompt token",
        "too many tokens",
        "token limit",
        "request payload too large",
    )

    if any(marker in lowered for marker in overflow_markers):
        return PipelineFailure(
            "TOKEN_OVERFLOW",
            "The provider rejected the prompt for exceeding its input "
            "limit. No automatic retry was attempted.",
        )

    return PipelineFailure(
        "LLM_API_ERROR",
        "The language-model request failed. No automatic retry was "
        f"attempted. Provider detail: {detail}",
    )


def _validation_message_builder(
    question: str,
    evidence: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Build a prompt for local checks without calling an API."""
    evidence_text = " ".join(str(item.get("text", "")) for item in evidence)
    return [{"role": "user", "content": f"{question}\n{evidence_text}"}]


def run_error_handling_checks() -> None:
    """Check defensive cases and print a Task 2 report; no API is called."""
    checks: list[dict[str, str]] = []

    try:
        fit_evidence_to_budget(
            "example question",
            [],
            _validation_message_builder,
            max_input_tokens=100,
        )
    except PipelineFailure as error:
        assert error.category == "EMPTY_RETRIEVAL"
        checks.append(
            {
                "case": "empty_retrieval",
                "result": "PASS",
                "handling": "controlled stop before generation",
            }
        )
        print("Empty retrieval handled safely: PASS")
    else:
        raise AssertionError("Empty retrieval was not rejected.")

    ranked_evidence = [
        {"chunk_id": "highest-ranked", "text": "A" * 200},
        {"chunk_id": "lower-ranked", "text": "B" * 200},
    ]
    fitted, estimate = fit_evidence_to_budget(
        "example question",
        ranked_evidence,
        _validation_message_builder,
        max_input_tokens=100,
    )
    assert [item["chunk_id"] for item in fitted] == ["highest-ranked"]
    assert estimate <= 100
    checks.append(
        {
            "case": "evidence_budget_reduction",
            "result": "PASS",
            "handling": "lowest-ranked evidence removed; source text preserved",
        }
    )
    print("Lowest-ranked evidence removed to fit the budget: PASS")

    try:
        fit_evidence_to_budget(
            "example question",
            [{"chunk_id": "oversized", "text": "X" * 1000}],
            _validation_message_builder,
            max_input_tokens=100,
        )
    except PipelineFailure as error:
        assert error.category == "TOKEN_OVERFLOW"
        checks.append(
            {
                "case": "prompt_still_oversized",
                "result": "PASS",
                "handling": "controlled stop before API request",
            }
        )
        print("Oversized prompt rejected before API call: PASS")
    else:
        raise AssertionError("Oversized prompt was not rejected.")

    provider_error = classify_api_failure(
        RuntimeError("maximum context length exceeded")
    )
    assert provider_error.category == "TOKEN_OVERFLOW"
    checks.append(
        {
            "case": "provider_token_limit_error",
            "result": "PASS",
            "handling": "classified; no automatic retry",
        }
    )
    print("Provider token-limit error classified safely: PASS")

    report = {
        "phase": 13,
        "task": 2,
        "task_name": "Defensive Error Handling",
        "status": "PASS",
        "api_calls_made": False,
        "checks": checks,
    }

    print("ERROR-HANDLING SUMMARY")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("PHASE 13 TASK 2: PASS")


if __name__ == "__main__":
    run_error_handling_checks()