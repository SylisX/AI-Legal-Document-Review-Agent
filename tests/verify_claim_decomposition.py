"""Verification for EGLR Phase 10 Task 1."""

from __future__ import annotations

from src.decomposition.claim_decomposer import ClaimDecomposer


def print_dependency_parse(
    decomposer: ClaimDecomposer,
    text: str,
) -> None:
    """Print the dependency parse for a legal claim."""
    doc = decomposer.parse(text)

    print("\nDependency parse:")
    print(
        f"{'TOKEN':<18}"
        f"{'POS':<8}"
        f"{'DEP':<12}"
        f"{'HEAD':<18}"
    )

    for token in doc:
        print(
            f"{token.text:<18}"
            f"{token.pos_:<8}"
            f"{token.dep_:<12}"
            f"{token.head.text:<18}"
        )


def verify_primary_coordination(
    decomposer: ClaimDecomposer,
) -> None:
    """Verify coordinated legal obligations."""
    text = (
        "The agreement permits either party to terminate the contract "
        "with thirty days' written notice and requires the terminating "
        "party to provide written notice."
    )

    print("\n[2] Primary legal claim:")
    print(text)

    print_dependency_parse(
        decomposer,
        text,
    )

    propositions = decomposer.decompose(text)

    print("\nAtomic propositions:")

    for index, proposition in enumerate(
        propositions,
        start=1,
    ):
        print(f"\nProposition {index}:")
        print(f"  Text: {proposition.text}")
        print(f"  Subject: {proposition.subject}")
        print(f"  Predicate: {proposition.predicate}")
        print(f"  Complements: {proposition.complements}")

    if len(propositions) != 2:
        raise RuntimeError(
            f"Expected 2 propositions, "
            f"got {len(propositions)}."
        )

    if not all(
        proposition.subject
        and proposition.predicate
        for proposition in propositions
    ):
        raise RuntimeError(
            "Every proposition must contain "
            "a subject and predicate."
        )

    combined = " ".join(
        proposition.text.lower()
        for proposition in propositions
    )

    if "terminate" not in combined:
        raise RuntimeError(
            "Termination proposition was not detected."
        )

    if "require" not in combined:
        raise RuntimeError(
            "Requirement proposition was not detected."
        )

    if any(
        proposition.text.rstrip().endswith(
            ("and", "or")
        )
        for proposition in propositions
    ):
        raise RuntimeError(
            "A proposition incorrectly ends "
            "with a coordinating conjunction."
        )

    if any(
        complement.rstrip().endswith(
            ("and", "or")
        )
        for proposition in propositions
        for complement in proposition.complements
    ):
        raise RuntimeError(
            "A complement incorrectly ends "
            "with a coordinating conjunction."
        )

    print("\nPrimary coordination validation: PASS")


def verify_negation(
    decomposer: ClaimDecomposer,
) -> None:
    """Verify preservation of negated legal claims."""
    text = (
        "The license does not permit the licensee "
        "to transfer the rights."
    )

    print("\n[3] Negation test:")
    print(text)

    propositions = decomposer.decompose(text)

    for proposition in propositions:
        print(f"  Text: {proposition.text}")
        print(f"  Subject: {proposition.subject}")
        print(f"  Predicate: {proposition.predicate}")

    if len(propositions) != 1:
        raise RuntimeError(
            "Expected 1 proposition for negation test, "
            f"got {len(propositions)}."
        )

    proposition = propositions[0]

    if "not" not in proposition.text.lower():
        raise RuntimeError(
            "Negation was not preserved "
            "in proposition text."
        )

    if proposition.subject != "The license":
        raise RuntimeError(
            "Negation test returned an unexpected subject: "
            f"{proposition.subject!r}"
        )

    if proposition.predicate != "permit":
        raise RuntimeError(
            "Negation test returned an unexpected predicate: "
            f"{proposition.predicate!r}"
        )

    print("Negation preservation: PASS")


def verify_passive_clause(
    decomposer: ClaimDecomposer,
) -> None:
    """Verify passive legal language."""
    text = (
        "The agreement is governed by the laws "
        "of Massachusetts."
    )

    print("\n[4] Passive legal-language test:")
    print(text)

    propositions = decomposer.decompose(text)

    for proposition in propositions:
        print(f"  Text: {proposition.text}")
        print(f"  Subject: {proposition.subject}")
        print(f"  Predicate: {proposition.predicate}")

    if len(propositions) != 1:
        raise RuntimeError(
            "Expected 1 proposition for passive test, "
            f"got {len(propositions)}."
        )

    proposition = propositions[0]

    if not proposition.subject:
        raise RuntimeError(
            "Passive proposition is missing a subject."
        )

    if proposition.predicate != "govern":
        raise RuntimeError(
            "Expected predicate 'govern', "
            f"got '{proposition.predicate}'."
        )

    print("Passive construction handling: PASS")


def verify_multiple_obligations(
    decomposer: ClaimDecomposer,
) -> None:
    """Verify another coordinated legal obligation."""
    text = (
        "The supplier shall deliver the goods and shall "
        "maintain adequate insurance throughout the term."
    )

    print("\n[5] Multiple-obligation test:")
    print(text)

    propositions = decomposer.decompose(text)

    for index, proposition in enumerate(
        propositions,
        start=1,
    ):
        print(
            f"  Proposition {index}: "
            f"{proposition.text}"
        )

    if len(propositions) != 2:
        raise RuntimeError(
            "Expected 2 propositions for "
            "multiple-obligation test, "
            f"got {len(propositions)}."
        )

    if not all(
        proposition.subject
        and proposition.predicate
        for proposition in propositions
    ):
        raise RuntimeError(
            "Multiple-obligation propositions must "
            "contain subjects and predicates."
        )

    combined = " ".join(
        proposition.text.lower()
        for proposition in propositions
    )

    if "deliver" not in combined:
        raise RuntimeError(
            "Delivery obligation was not detected."
        )

    if "maintain" not in combined:
        raise RuntimeError(
            "Insurance obligation was not detected."
        )

    print(
        "Multiple-obligation decomposition: PASS"
    )


def main() -> None:
    """Run all Phase 10 Task 1 verification checks."""
    print(
        "DEPENDENCY-BASED CLAIM DECOMPOSITION"
    )

    print("\n[1] Loading spaCy dependency parser...")

    decomposer = ClaimDecomposer()

    print(
        f"Model: {decomposer.model_name}"
    )

    print(
        f"Pipeline: {decomposer.nlp.pipe_names}"
    )

    print(
        "Dependency parser:",
        decomposer.nlp.has_pipe("parser"),
    )

    print("Parser initialization: PASS")

    verify_primary_coordination(
        decomposer
    )

    verify_negation(
        decomposer
    )

    verify_passive_clause(
        decomposer
    )

    verify_multiple_obligations(
        decomposer
    )

    print("\n[6] Decomposition validation:")
    print(
        "All legal-language checks: PASS"
    )
    print(
        "Dependency-based decomposition: PASS"
    )


if __name__ == "__main__":
    main()