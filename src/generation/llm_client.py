"""Secure, provider-neutral LLM API client for EGLR.

Supports OpenAI, Groq, and Google Gemini via a unified chat-completion interface.
Credentials and configuration are loaded strictly from the environment / .env file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Literal

from dotenv import load_dotenv
from groq import Groq
from openai import OpenAI


Provider = Literal["openai", "groq", "gemini"]

SUPPORTED_PROVIDERS: set[Provider] = {"openai", "groq", "gemini"}


class LLMConfigurationError(RuntimeError):
    """Raised when the LLM client is misconfigured or credentials are missing."""


@dataclass(frozen=True)
class LLMSettings:
    """Non-secret LLM connection settings loaded from environment variables."""

    provider: Provider
    model: str


def load_llm_settings() -> LLMSettings:
    """Load and validate provider and model settings from the environment."""
    load_dotenv()

    raw_provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    model = os.getenv("LLM_MODEL", "").strip()

    if raw_provider not in SUPPORTED_PROVIDERS:
        raise LLMConfigurationError(
            f"Invalid LLM_PROVIDER '{raw_provider}'. Must be one of: "
            f"{', '.join(sorted(SUPPORTED_PROVIDERS))}."
        )

    if not model:
        raise LLMConfigurationError(
            "LLM_MODEL is required. Set it in the local .env file or environment."
        )

    return LLMSettings(provider=raw_provider, model=model)  # type: ignore[arg-type]


def _get_api_key(provider: Provider) -> str:
    """Read the provider-specific API key securely from environment variables."""
    key_env_vars: dict[Provider, str] = {
        "openai": "OPENAI_API_KEY",
        "groq": "GROQ_API_KEY",
        "gemini": "GEMINI_API_KEY",
    }
    variable = key_env_vars[provider]

    load_dotenv()
    api_key = os.getenv(variable, "").strip()

    if not api_key:
        raise LLMConfigurationError(
            f"Missing {variable}. Configure it in your .env file or secret manager; "
            "never hard-code API credentials."
        )

    return api_key


class LLMClient:
    """Provider-neutral chat completion client for OpenAI, Groq, and Gemini."""

    def __init__(self, settings: LLMSettings | None = None) -> None:
        self.settings = settings or load_llm_settings()
        api_key = _get_api_key(self.settings.provider)

        if self.settings.provider == "openai":
            self._client: Any = OpenAI(api_key=api_key)
        elif self.settings.provider == "groq":
            self._client = Groq(api_key=api_key)
        elif self.settings.provider == "gemini":
            from google import genai

            self._client = genai.Client(api_key=api_key)

    @property
    def provider(self) -> Provider:
        return self.settings.provider

    @property
    def model(self) -> str:
        return self.settings.model

    def _complete_gemini(
        self,
        messages: list[dict[str, str]],
        **kwargs: Any,
    ) -> SimpleNamespace:
        """Translate OpenAI-style messages and call Gemini's generate_content API."""
        from google.genai import types

        system_parts: list[str] = []
        conversation_parts: list[types.Content] = []

        for message in messages:
            role = message.get("role")
            content = message.get("content", "")

            if role == "system":
                system_parts.append(content)
            elif role == "user":
                conversation_parts.append(
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=content)],
                    )
                )
            elif role == "assistant":
                conversation_parts.append(
                    types.Content(
                        role="model",
                        parts=[types.Part.from_text(text=content)],
                    )
                )

        config_args: dict[str, Any] = {}
        if "temperature" in kwargs:
            config_args["temperature"] = kwargs["temperature"]

        if system_parts:
            config_args["system_instruction"] = "\n\n".join(system_parts)

        response_format = kwargs.get("response_format")
        if (
            isinstance(response_format, dict)
            and response_format.get("type") == "json_object"
        ):
            config_args["response_mime_type"] = "application/json"

        response = self._client.models.generate_content(
            model=self.settings.model,
            contents=conversation_parts,
            config=types.GenerateContentConfig(**config_args),
        )

        # Extract candidates safely against empty-response/safety filter blocks
        candidates = getattr(response, "candidates", None) or []
        candidate = candidates[0] if candidates else None

        finish_reason = getattr(candidate, "finish_reason", None)
        if finish_reason is not None:
            finish_reason = str(finish_reason).lower()

        text_content = getattr(response, "text", None)
        if text_content is None and candidate and candidate.content and candidate.content.parts:
            text_content = candidate.content.parts[0].text

        # Extract usage metrics
        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = getattr(usage, "prompt_token_count", None) if usage else None
        completion_tokens = getattr(usage, "candidates_token_count", None) if usage else None

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=text_content),
                    finish_reason=finish_reason,
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=(
                    prompt_tokens + completion_tokens
                    if prompt_tokens is not None and completion_tokens is not None
                    else None
                ),
            ),
        )

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        **kwargs: Any,
    ) -> Any:
        """Execute a chat completion returning a compatible response structure."""
        if self.provider == "gemini":
            return self._complete_gemini(messages, **kwargs)

        return self._client.chat.completions.create(
            model=self.settings.model,
            messages=messages,
            **kwargs,
        )


def create_llm_client() -> LLMClient:
    """Construct a validated LLM client using .env settings."""
    return LLMClient()