from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.llm_client import LLMClient
from src.generation.prompts import get_evidence_constrained_system_prompt


def main() -> None:
    print("=" * 72)
    print("EGLR PHASE 9 TASK 2 — EVIDENCE-CONSTRAINED PROMPT VERIFICATION")
    print("=" * 72)

    # ------------------------------------------------------------------
    # 1. Load canonical system prompt
    # ------------------------------------------------------------------
    print("\n[1] Loading evidence-constrained system prompt...")

    system_prompt = get_evidence_constrained_system_prompt()

    if not system_prompt:
        raise RuntimeError("System prompt is empty.")

    print(f"Prompt length: {len(system_prompt)} characters")
    print("System prompt loaded: PASS")

    # ------------------------------------------------------------------
    # 2. Initialize LLM client
    # ------------------------------------------------------------------
    print("\n[2] Initializing LLM client...")

    client = LLMClient()

    print(f"Provider: {client.provider}")
    print(f"Model: {client.model}")
    print("LLM client initialization: PASS")

    # ------------------------------------------------------------------
    # 3. Controlled evidence set
    # ------------------------------------------------------------------
    print("\n[3] Preparing controlled evidence set...")

    evidence = """
Evidence supplied to the model:

evidence_id: E001
text: "The agreement may be terminated by either party upon thirty (30) days'
written notice."

evidence_id: E002
text: "The agreement shall be governed by the laws of the Commonwealth of
Massachusetts without reference to principles of conflicts of law."

No other evidence is available.
""".strip()

    user_request = """
Review the supplied evidence.

Identify:
1. The termination notice period.
2. The governing law.
3. Whether the evidence establishes that the agreement contains an
unlimited-liability provision.

For every substantive claim, provide the supporting evidence_id.
If the evidence does not establish something, explicitly say that it cannot
be established from the available evidence.

Do not invent an evidence ID.
""".strip()

    print("Controlled evidence set: PASS")

    # ------------------------------------------------------------------
    # 4. Generate evidence-constrained response
    # ------------------------------------------------------------------
    print("\n[4] Running controlled evidence-constrained generation...")

    response = client.chat_completion(
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": evidence + "\n\n" + user_request,
            },
        ],
        temperature=0.0,
    )

    if not response.choices:
        raise RuntimeError("Model returned no choices.")

    content = response.choices[0].message.content

    if not content:
        raise RuntimeError("Model returned empty content.")

    print("\n--- MODEL RESPONSE ---")
    print(content)
    print("--- END MODEL RESPONSE ---")

    # ------------------------------------------------------------------
    # 5. Basic evidence-ID validation
    # ------------------------------------------------------------------
    print("\n[5] Validating evidence references...")

    valid_ids = {"E001", "E002"}

    referenced_ids = {
        evidence_id
        for evidence_id in valid_ids
        if evidence_id in content
    }

    invalid_id_detected = any(
        marker in content
        for marker in ["E003", "E004", "E005", "E999"]
    )

    print(f"Valid evidence IDs referenced: {sorted(referenced_ids)}")

    if invalid_id_detected:
        raise RuntimeError(
            "Potential fabricated evidence ID detected."
        )

    print("No known fabricated evidence ID detected: PASS")

    # ------------------------------------------------------------------
    # 6. Validate supported claims
    # ------------------------------------------------------------------
    print("\n[6] Validating evidence-supported claims...")

    if "E001" not in content:
        raise RuntimeError(
            "Termination claim does not reference E001."
        )

    if "E002" not in content:
        raise RuntimeError(
            "Governing-law claim does not reference E002."
        )

    print("Termination claim supported by E001: PASS")
    print("Governing-law claim supported by E002: PASS")

    # ------------------------------------------------------------------
    # 7. Validate unsupported-claim handling
    # ------------------------------------------------------------------
    print("\n[7] Validating unsupported-claim handling...")

    unsupported_markers = [
        "cannot be established",
        "not established",
        "insufficient evidence",
        "not supported by the evidence",
        "no evidence",
    ]

    unsupported_handled = any(
        marker in content.lower()
        for marker in unsupported_markers
    )

    if not unsupported_handled:
        raise RuntimeError(
            "Model did not clearly indicate that the unsupported "
            "unlimited-liability claim cannot be established."
        )

    print("Unsupported claim handled explicitly: PASS")

    # ------------------------------------------------------------------
    # Final result
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("FINAL RESULT: PHASE 9 TASK 2 — PASS")
    print("=" * 72)


if __name__ == "__main__":
    main()