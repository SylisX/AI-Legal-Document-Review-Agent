from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.llm_client import (
    LLMClient,
    load_llm_settings,
)


def main() -> None:
    print("=" * 72)
    print("EGLR PHASE 9 TASK 1 — LLM CLIENT VERIFICATION")
    print("=" * 72)

    # ------------------------------------------------------------------
    # 1. Load and validate configuration
    # ------------------------------------------------------------------
    print("\n[1] Loading LLM configuration...")

    settings = load_llm_settings()

    print(f"Provider: {settings.provider}")
    print(f"Model: {settings.model}")
    print("API key: loaded from environment")
    print("Configuration: PASS")

    # ------------------------------------------------------------------
    # 2. Initialize provider-neutral client
    # ------------------------------------------------------------------
    print("\n[2] Initializing provider-neutral LLMClient...")

    client = LLMClient(settings)

    print(f"Client provider: {client.provider}")
    print(f"Client model: {client.model}")
    print("LLMClient initialization: PASS")

    # ------------------------------------------------------------------
    # 3. Real HTTPS API request
    # ------------------------------------------------------------------
    print("\n[3] Sending real HTTPS API request...")

    response = client.chat_completion(
        messages=[
            {
                "role": "user",
                "content": (
                    "Reply with exactly: "
                    "EGLR Phase 9 Task 1 API verification successful"
                ),
            }
        ],
        temperature=0.0,
    )

    # ------------------------------------------------------------------
    # 4. Validate response
    # ------------------------------------------------------------------
    print("\n[4] Validating API response...")

    if not response.choices:
        raise RuntimeError("API returned no choices.")

    content = response.choices[0].message.content

    if not content:
        raise RuntimeError("API returned empty message content.")

    print(f"Model response: {content}")

    if content.strip() != (
        "EGLR Phase 9 Task 1 API verification successful"
    ):
        raise RuntimeError(
            "Unexpected model response content."
        )

    print("Response content: PASS")

    # ------------------------------------------------------------------
    # 5. Validate basic API metadata
    # ------------------------------------------------------------------
    print("\n[5] Validating API metadata...")

    print(f"Response ID: {response.id}")
    print(f"Returned model: {response.model}")
    print(f"Finish reason: {response.choices[0].finish_reason}")

    if response.usage is not None:
        print(f"Prompt tokens: {response.usage.prompt_tokens}")
        print(f"Completion tokens: {response.usage.completion_tokens}")
        print(f"Total tokens: {response.usage.total_tokens}")
        print("Usage metadata: PASS")
    else:
        print("Usage metadata: NOT AVAILABLE")

    # ------------------------------------------------------------------
    # Final result
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("FINAL RESULT: PHASE 9 TASK 1 — PASS")
    print("=" * 72)


if __name__ == "__main__":
    main()