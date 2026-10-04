from __future__ import annotations

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.llm_client import create_llm_client
from src.generation.telemetry import run_tracked_completion


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(name)s | %(message)s",
)


def main() -> None:
    print("=" * 72)
    print("EGLR PHASE 9 TASK 4 — LLM TELEMETRY VERIFICATION")
    print("=" * 72)

    print("\n[1] Initializing LLM client...")

    client = create_llm_client()

    print(f"Provider: {client.provider}")
    print(f"Model: {client.model}")
    print("LLM client initialization: PASS")

    messages = [
        {
            "role": "system",
            "content": (
                "You are an evidence-grounded legal document review assistant. "
                "Answer only from the supplied evidence."
            ),
        },
        {
            "role": "user",
            "content": (
                "Evidence E001: Either party may terminate this agreement "
                "upon thirty (30) days written notice.\n\n"
                "State the termination notice period in one sentence."
            ),
        },
    ]

    print("\n[2] Controlled evidence request prepared")
    print("Evidence ID: E001")
    print("Evidence preparation: PASS")

    print("\n[3] Sending real HTTPS API request...")
    print("Temperature: 0.0")

    response, telemetry = run_tracked_completion(
        client,
        messages,
        temperature=0.0,
    )

    content = getattr(response.choices[0].message, "content", "")

    print("\n[4] Model response:")
    print(content)

    print("\n[5] Telemetry:")
    print(f"Provider: {telemetry.provider}")
    print(f"Model: {telemetry.model}")
    print(f"Temperature: {telemetry.temperature}")
    print(f"Prompt tokens: {telemetry.prompt_tokens}")
    print(f"Completion tokens: {telemetry.completion_tokens}")
    print(f"Latency (ms): {telemetry.latency_ms}")

    telemetry_valid = (
        telemetry.temperature == 0.0
        and telemetry.prompt_tokens > 0
        and telemetry.completion_tokens > 0
        and telemetry.latency_ms > 0
    )

    if telemetry_valid:
        print("Telemetry values: PASS")
    else:
        print("Telemetry values: FAIL")
        raise RuntimeError("Required telemetry validation failed.")

    print("\n[6] Required Task 4 fields:")
    print("Prompt token logging: PASS")
    print("Completion token logging: PASS")
    print("Latency logging: PASS")
    print("Temperature 0.0: PASS")

    print("\n[7] Structured telemetry record:")
    print(telemetry.as_dict())

    print("\nFINAL RESULT: PHASE 9 TASK 4 — PASS")


if __name__ == "__main__":
    main()