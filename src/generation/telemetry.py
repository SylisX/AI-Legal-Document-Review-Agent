"""LLM completion telemetry for EGLR Phase 9 Task 4.

Task 4 scope:
- Force temperature to 0.0 for the tracked completion.
- Measure request latency.
- Extract prompt and completion token usage.
- Log telemetry without exposing API credentials or prompt content.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from typing import Any

from .llm_client import LLMClient

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CompletionTelemetry:
    """Non-sensitive metadata collected for one LLM completion."""

    provider: str
    model: str
    temperature: float
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float

    def as_dict(self) -> dict[str, Any]:
        """Return telemetry as a serializable dictionary."""
        return asdict(self)


def run_tracked_completion(
    client: LLMClient,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    **kwargs: Any,
) -> tuple[Any, CompletionTelemetry]:
    """Run an LLM completion and record required telemetry.

    Phase 9 Task 4 requires temperature 0.0, so any other temperature
    is rejected rather than silently changing the experiment conditions.
    """

    if temperature != 0.0:
        raise ValueError(
            "Phase 9 Task 4 requires temperature=0.0."
        )

    start_time = time.perf_counter()

    response = client.chat_completion(
        messages=messages,
        temperature=0.0,
        **kwargs,
    )

    latency_ms = (time.perf_counter() - start_time) * 1000.0

    usage = getattr(response, "usage", None)
    if usage is None:
        raise RuntimeError(
            "LLM response did not contain usage metadata."
        )

    prompt_tokens = getattr(usage, "prompt_tokens", None)
    completion_tokens = getattr(usage, "completion_tokens", None)

    if not isinstance(prompt_tokens, int):
        raise RuntimeError(
            "LLM response did not contain a valid prompt_tokens value."
        )

    if not isinstance(completion_tokens, int):
        raise RuntimeError(
            "LLM response did not contain a valid completion_tokens value."
        )

    telemetry = CompletionTelemetry(
        provider=client.provider,
        model=client.model,
        temperature=0.0,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=round(latency_ms, 3),
    )

    LOGGER.info(
        "LLM completion telemetry: %s",
        telemetry.as_dict(),
    )

    return response, telemetry