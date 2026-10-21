from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "phase16_task1_error_taxonomy.json"

TAXONOMY: list[dict[str, Any]] = [
    {
        "category": "Retrieval Miss",
        "operational_definition": (
            "No retrieved chunk in the initial scoped Hybrid RRF candidate "
            "pool overlaps a valid gold answer span for the target question."
        ),
        "evidence_required": [
            "Question has at least one valid gold answer span.",
            "Candidate chunks are checked against the gold span in the "
            "original contract text.",
            "The candidate pool is the one passed from Hybrid RRF to the "
            "Cross-Encoder.",
        ],
        "classification_basis": "Can be checked from saved retrieval and gold-span data.",
        "limitations": [
            "This is a miss relative to the available gold spans and selected "
            "candidate pool; it does not prove that no other useful evidence "
            "exists in the contract."
        ],
    },
    {
        "category": "Reranker Suppression",
        "operational_definition": (
            "At least one chunk overlapping a valid gold answer span is in "
            "the Hybrid RRF candidate pool, but no such chunk remains in "
            "the final top-five evidence selected after Cross-Encoder "
            "reranking."
        ),
        "evidence_required": [
            "The initial Hybrid RRF candidate pool contains a gold-span "
            "overlap.",
            "The final reranked top-five evidence contains no gold-span "
            "overlap.",
            "The candidate pool used by the Cross-Encoder matches the "
            "Hybrid RRF candidate pool.",
        ],
        "classification_basis": "Can be checked from saved candidate, reranking, and gold-span data.",
        "limitations": [
            "The classification depends on the chosen top-five evidence "
            "cutoff."
        ],
    },
    {
        "category": "LLM Misinterpretation",
        "operational_definition": (
            "Relevant evidence is present in the final evidence supplied to "
            "the generator, but the generated answer or claim contradicts "
            "that evidence, invents a material fact, or materially "
            "misstates it."
        ),
        "evidence_required": [
            "The source passage and generated claim or answer are compared.",
            "An automated NLI label may flag a candidate for review but is "
            "not sufficient by itself to confirm this category.",
        ],
        "classification_basis": "Requires review of the answer against its source evidence.",
        "limitations": [
            "Do not infer this category from an unsupported NLI label alone.",
            "Do not describe this review as attorney review unless a lawyer "
            "actually performed it."
        ],
    },
    {
        "category": "Verifier Error",
        "operational_definition": (
            "An NLI verifier label conflicts with an independently assessed "
            "support relationship between the claim and its cited evidence."
        ),
        "evidence_required": [
            "The claim and cited evidence are assessed independently of the "
            "automated NLI label.",
            "A reference judgment is recorded for the claim-evidence pair.",
        ],
        "classification_basis": (
            "Cannot be confirmed from the verifier's own output alone; "
            "requires independent reference judgments."
        ),
        "limitations": [
            "Without independent human-rated or gold labels, record only a "
            "suspected verifier-error candidate.",
            "Do not count suspected candidates as confirmed verifier errors."
        ],
    },
]

CLASSIFICATION_RULES = [
    (
        "Apply categories to the scoped review pipeline and its saved "
        "evidence artifacts."
    ),
    (
        "Use Retrieval Miss when no gold-span-overlapping chunk is present "
        "in the initial candidate pool."
    ),
    (
        "Use Reranker Suppression when a gold-span-overlapping chunk is in "
        "the initial pool but none is in the final top-five evidence."
    ),
    (
        "Assess LLM Misinterpretation only when relevant evidence reached "
        "the generator and the answer is checked against that evidence."
    ),
    (
        "Assess Verifier Error only against an independent reference "
        "judgment; NLI output is not its own ground truth."
    ),
    (
        "If the evidence is insufficient to decide, mark the case "
        "unresolved rather than forcing one of the four categories."
    ),
    (
        "For later frequency reporting, use one primary root cause per "
        "confirmed failure, chosen at the earliest demonstrable pipeline "
        "stage. Preserve any secondary contributing causes separately."
    ),
    (
        "Report unresolved and suspected cases separately from confirmed "
        "errors."
    ),
]


def main() -> None:
    report = {
        "phase": 16,
        "task": 1,
        "status": "taxonomy_defined",
        "title": "Error and Failure Mode Taxonomy",
        "categories": TAXONOMY,
        "classification_rules": CLASSIFICATION_RULES,
        "scope_note": (
            "This file defines the classification rubric. It does not "
            "classify benchmark cases or calculate category frequencies."
        ),
        "api_calls_made": False,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("ERROR CLASSIFICATION TAXONOMY")
    print("------------------------------------------------")
    for category in TAXONOMY:
        print(f"\n{category['category']}")
        print(f"  Definition: {category['operational_definition']}")
        print(f"  Basis: {category['classification_basis']}")

    print("\nClassification rules")
    for rule in CLASSIFICATION_RULES:
        print(f"  - {rule}")

    print("\nThis task defines the rubric; it does not classify cases or count errors.")
    print(f"JSON output: {OUTPUT_PATH}")
    print("No API calls were made.")
    print("PHASE 16 TASK 1: PASS")


if __name__ == "__main__":
    main()