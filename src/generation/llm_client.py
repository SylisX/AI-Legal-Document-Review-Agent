"""Secure, provider-neutral LLM API client for EGLR Phase 9.

Task 1 scope:
- Load API credentials from environment variables / .env.
- Support OpenAI and Groq clients behind one interface.
- Never accept or store API keys in source code.
- Do not implement prompts, schemas, or telemetry here; those are later Phase 9 tasks.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal

from dotenv import load_dotenv
from groq import Groq
from openai import OpenAI


Provider = Literal["openai", "groq"]


class LLMConfigurationError(RuntimeError):
    """Raised when the LLM client is not securely configured."""


@dataclass(frozen=True)
class LLMSettings:
    """Non-secret LLM connection settings loaded from the environment."""

    provider: Provider
    model: str


def load_llm_settings() -> LLMSettings:
    """Load provider/model settings and validate the selected provider."""
    load_dotenv()

    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    model = os.getenv("LLM_MODEL", "").strip()

    if provider not in {"openai", "groq"}:
        raise LLMConfigurationError(
            "LLM_PROVIDER must be either 'openai' or 'groq'."
        )

    if not model:
        raise LLMConfigurationError(
            "LLM_MODEL is required. Set it in the local .env file."
        )

    return LLMSettings(provider=provider, model=model)


def _get_api_key(provider: Provider) -> str:
    """Read the API key only from the provider-specific environment variable."""
    variable = "OPENAI_API_KEY" if provider == "openai" else "GROQ_API_KEY"

    load_dotenv()

    api_key = os.getenv(variable, "").strip()

    if not api_key:
        raise LLMConfigurationError(
            f"Missing {variable}. Set it in the local .env file or deployment "
            "secret manager; never hard-code the key."
        )

    return api_key


class LLMClient:
    """Provider-neutral secure LLM client using official Python SDKs over HTTPS."""

    def __init__(self, settings: LLMSettings | None = None) -> None:
        self.settings = settings or load_llm_settings()
        api_key = _get_api_key(self.settings.provider)

        if self.settings.provider == "openai":
            self._client: Any = OpenAI(api_key=api_key)
        else:
            self._client = Groq(api_key=api_key)

    @property
    def provider(self) -> Provider:
        return self.settings.provider

    @property
    def model(self) -> str:
        return self.settings.model

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        **kwargs: Any,
    ) -> Any:
        """Send a basic chat-completion request.

        Prompt policy, structured-output validation, and usage/latency logging
        are intentionally handled by later Phase 9 tasks.
        """
        return self._client.chat.completions.create(
            model=self.settings.model,
            messages=messages,
            **kwargs,
        )


def create_llm_client() -> LLMClient:
    """Construct a validated provider-neutral LLM client."""
    return LLMClient()