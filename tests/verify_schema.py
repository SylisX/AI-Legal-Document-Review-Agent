from __future__ import annotations

from pathlib import Path
import json
import sys

from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.llm_client import LLMClient
from src.generation.prompts import get_evidence_constrained_system_prompt
from src.generation.schemas import AtomicClaim, LegalReview


def main() -> None:
    print("=" * 72)
    print("EGLR PHASE 9 TASK 3 — PYDANTIC JSON SCHEMA VERIFICATION")
    print("=" * 72)

    # ------------------------------------------------------------------
    # 1. Validate a known-good object
    # ------------------------------------------------------------------
    print("\n[1] Validating known-good LegalReview object...")

    valid_review = LegalReview(
        review_summary=(
            "The agreement permits termination by either party "
            "upon thirty days' written notice."
        ),
        atomic_claims=[
            AtomicClaim(
                claim=(
                    "Either party may terminate the agreement "
                    "upon thirty days' written notice."
                ),
                cited_evidence_ids=["E001"],
            )
        ],
        cited_evidence_ids=["E001"],
    )

    print(valid_review.model_dump_json(indent=2))
    print("Valid object validation: PASS")

    # ------------------------------------------------------------------
    # 2. Verify unexpected fields are rejected
    # ------------------------------------------------------------------
    print("\n[2] Testing rejection of unexpected fields...")

    invalid_extra_field = {
        "review_summary": "Test review.",
        "atomic_claims": [],
        "cited_evidence_ids": [],
        "unexpected_field": "must be rejected",
    }

    try:
        LegalReview.model_validate(invalid_extra_field)
    except ValidationError as exc:
        print("Unexpected field rejected: PASS")
        print(f"Validation errors: {len(exc.errors())}")
    else:
        raise RuntimeError(
            "Unexpected field was accepted. "
            "Pydantic extra-field enforcement failed."
        )

    # ------------------------------------------------------------------
    # 3. Verify required fields are enforced
    # ------------------------------------------------------------------
    print("\n[3] Testing rejection of missing required fields...")

    invalid_missing_field = {
        "review_summary": "Test review.",
        "atomic_claims": [],
    }

    try:
        LegalReview.model_validate(invalid_missing_field)
    except ValidationError as exc:
        print("Missing required field rejected: PASS")
        print(f"Validation errors: {len(exc.errors())}")
    else:
        raise RuntimeError(
            "Missing required field was accepted."
        )

    # ------------------------------------------------------------------
    # 4. Initialize LLM
    # ------------------------------------------------------------------
    print("\n[4] Initializing LLM client...")

    client = LLMClient()

    print(f"Provider: {client.provider}")
    print(f"Model: {client.model}")
    print("LLM client initialization: PASS")

    # ------------------------------------------------------------------
    # 5. Controlled evidence
    # ------------------------------------------------------------------
    print("\n[5] Preparing controlled legal evidence...")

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
Generate a structured legal review from the supplied evidence.

Requirements:
- review_summary must summarize only what the evidence establishes.
- atomic_claims must contain individual substantive claims.
- Every atomic claim must include the evidence IDs supporting that claim.
- cited_evidence_ids must contain the evidence IDs used by the review.
- Do not invent evidence IDs.
- Return ONLY valid JSON.
- Use exactly these top-level fields:
  review_summary
  atomic_claims
  cited_evidence_ids

Each atomic_claims item must contain exactly:
  claim
  cited_evidence_ids

Determine the termination notice and governing law from the evidence.
Do not assert an unlimited-liability provision because no such evidence
was supplied.
""".strip()

    print("Controlled evidence: PASS")

    # ------------------------------------------------------------------
    # 6. Generate structured JSON
    # ------------------------------------------------------------------
    print("\n[6] Requesting structured JSON from LLM...")

    response = client.chat_completion(
        messages=[
            {
                "role": "system",
                "content": get_evidence_constrained_system_prompt(),
            },
            {
                "role": "user",
                "content": evidence + "\n\n" + user_request,
            },
        ],
        temperature=0.0,
        response_format={"type": "json_object"},
    )

    if not response.choices:
        raise RuntimeError("LLM returned no choices.")

    raw_content = response.choices[0].message.content

    if not raw_content:
        raise RuntimeError("LLM returned empty content.")

    print("\n--- RAW MODEL JSON ---")
    print(raw_content)
    print("--- END RAW MODEL JSON ---")

    # ------------------------------------------------------------------
    # 7. Parse JSON
    # ------------------------------------------------------------------
    print("\n[7] Parsing model response as JSON...")

    try:
        parsed_json = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Model response was not valid JSON: {exc}"
        ) from exc

    if not isinstance(parsed_json, dict):
        raise RuntimeError(
            "Model JSON root must be an object."
        )

    print("JSON parsing: PASS")

    # ------------------------------------------------------------------
    # 8. Validate JSON with Pydantic
    # ------------------------------------------------------------------
    print("\n[8] Validating LLM output with LegalReview...")

    validated_review = LegalReview.model_validate(parsed_json)

    print("Pydantic validation: PASS")

    print("\n--- VALIDATED LEGAL REVIEW ---")
    print(validated_review.model_dump_json(indent=2))
    print("--- END VALIDATED LEGAL REVIEW ---")

    # ------------------------------------------------------------------
    # 9. Validate evidence IDs
    # ------------------------------------------------------------------
    print("\n[9] Validating cited evidence IDs...")

    valid_evidence_ids = {"E001", "E002"}

    cited_ids = set(validated_review.cited_evidence_ids)

    for claim in validated_review.atomic_claims:
        cited_ids.update(claim.cited_evidence_ids)

    invalid_ids = cited_ids - valid_evidence_ids

    if invalid_ids:
        raise RuntimeError(
            f"Invalid evidence IDs detected: {sorted(invalid_ids)}"
        )

    if "E001" not in cited_ids:
        raise RuntimeError(
            "Expected termination evidence E001 was not cited."
        )

    if "E002" not in cited_ids:
        raise RuntimeError(
            "Expected governing-law evidence E002 was not cited."
        )

    print(f"Cited evidence IDs: {sorted(cited_ids)}")
    print("Evidence-ID validation: PASS")

    # ------------------------------------------------------------------
    # Final result
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("FINAL RESULT: PHASE 9 TASK 3 — PASS")
    print("=" * 72)


if __name__ == "__main__":
    main()