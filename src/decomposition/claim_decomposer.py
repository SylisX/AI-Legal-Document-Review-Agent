"""Dependency-based atomic claim decomposition for EGLR Phase 10 Task 1."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import spacy
from spacy.tokens import Doc, Token


@dataclass(frozen=True)
class AtomicProposition:
    """One atomic proposition extracted from a legal claim."""

    text: str
    subject: str
    predicate: str
    complements: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return asdict(self)


class ClaimDecomposer:
    """Decompose legal claims using spaCy dependency parsing."""

    SUBJECT_DEPS = {
        "nsubj",
        "nsubjpass",
        "csubj",
    }

    PREDICATE_DEPS = {
        "ROOT",
        "conj",
    }

    COMPLEMENT_DEPS = {
        "dobj",
        "obj",
        "attr",
        "oprd",
        "prep",
        "xcomp",
        "ccomp",
    }

    AUXILIARY_DEPS = {
        "aux",
        "auxpass",
        "neg",
    }

    def __init__(
        self,
        model_name: str = "en_core_web_sm",
    ) -> None:
        self.model_name = model_name
        self.nlp = spacy.load(model_name)

        if not self.nlp.has_pipe("parser"):
            raise RuntimeError(
                f"spaCy model '{model_name}' does not contain "
                "a dependency parser."
            )

    def parse(self, text: str) -> Doc:
        """Parse input text with the dependency parser."""
        if not text or not text.strip():
            raise ValueError("Input claim cannot be empty.")

        return self.nlp(text.strip())

    @staticmethod
    def _subtree_text(token: Token) -> str:
        """Return the textual span covered by a dependency subtree."""
        tokens = sorted(
            token.subtree,
            key=lambda item: item.i,
        )

        if not tokens:
            return token.text

        return token.doc[
            tokens[0].i : tokens[-1].i + 1
        ].text.strip()

    @classmethod
    def _find_subject(cls, predicate: Token) -> str:
        """
        Find the subject governing a predicate.

        Direct subjects are preferred. If a predicate does not have a
        direct subject, the dependency tree is traversed upward until
        a governing subject is found.

        This supports coordinated predicates such as:

            The agreement permits X and requires Y.

        where 'requires' may inherit the subject from a higher predicate.
        """
        current = predicate

        visited: set[int] = set()

        while current is not None:
            if current.i in visited:
                break

            visited.add(current.i)

            subjects = [
                child
                for child in current.children
                if child.dep_ in cls.SUBJECT_DEPS
            ]

            if subjects:
                return cls._subtree_text(subjects[0])

            parent = current.head

            if parent == current:
                break

            current = parent

        return ""

    @classmethod
    def _is_predicate_token(
        cls,
        token: Token,
    ) -> bool:
        """Return whether a token represents a clause-level predicate."""
        return (
            token.pos_ in {"VERB", "AUX"}
            and token.dep_ in cls.PREDICATE_DEPS
        )

    @classmethod
    def _coordination_roots(
        cls,
        predicate: Token,
    ) -> list[Token]:
        """
        Find verbal coordinated predicates below a dependency node.

        Only verbal/auxiliary conjunctions are treated as separate
        propositions. Noun coordination remains part of the same
        proposition.
        """
        roots: list[Token] = []

        for descendant in predicate.subtree:
            if (
                descendant is not predicate
                and descendant.dep_ == "conj"
                and descendant.pos_ in {"VERB", "AUX"}
            ):
                roots.append(descendant)

        return roots

    @classmethod
    def _trimmed_subtree_tokens(
        cls,
        token: Token,
    ) -> list[Token]:
        """
        Return dependency-subtree tokens while excluding separately
        coordinated verbal propositions and their conjunction markers.
        """
        tokens = set(token.subtree)

        coordinated_predicates = cls._coordination_roots(token)

        for coordinated in coordinated_predicates:
            # Remove the entire coordinated proposition.
            tokens.difference_update(coordinated.subtree)

            # spaCy may attach the coordinating conjunction to the
            # coordination parent rather than the coordinated verb.
            for child in token.children:
                if child.dep_ == "cc":
                    tokens.discard(child)

            # Also handle a conjunction attached directly to the
            # coordinated predicate.
            for child in coordinated.children:
                if child.dep_ == "cc":
                    tokens.discard(child)

        return sorted(
            tokens,
            key=lambda item: item.i,
        )

    @staticmethod
    def _tokens_to_text(
        tokens: list[Token],
    ) -> str:
        """Reconstruct readable text from selected dependency tokens."""
        if not tokens:
            return ""

        text = "".join(
            token.text_with_ws
            for token in tokens
        ).strip()

        # Clean spaces before common punctuation.
        replacements = {
            " ,": ",",
            " .": ".",
            " ;": ";",
            " :": ":",
            " )": ")",
            "( ": "(",
        }

        for old, new in replacements.items():
            text = text.replace(old, new)

        return text

    @classmethod
    def _predicate_complements(
        cls,
        predicate: Token,
    ) -> tuple[str, ...]:
        """
        Extract direct predicate complements.

        Coordinated verbal propositions are excluded from another
        predicate's complements.
        """
        complements: list[str] = []

        for child in predicate.children:
            if child.dep_ not in cls.COMPLEMENT_DEPS:
                continue

            tokens = cls._trimmed_subtree_tokens(child)

            if not tokens:
                continue

            # A coordinating conjunction may remain at the boundary of
            # a dependency subtree. Remove it explicitly.
            while tokens and tokens[-1].dep_ == "cc":
                tokens.pop()

            if not tokens:
                continue

            text = cls._tokens_to_text(tokens)

            if not text:
                continue

            # A final conjunction is not a substantive complement.
            stripped_lower = text.lower().rstrip()

            for conjunction in (" and", " or"):
                if stripped_lower.endswith(conjunction):
                    text = text[
                        : -len(conjunction)
                    ].rstrip()

            if text:
                complements.append(text)

        return tuple(complements)

    @staticmethod
    def _predicate_text(
        predicate: Token,
    ) -> str:
        """Return the normalized predicate lemma."""
        return predicate.lemma_

    @classmethod
    def _predicate_phrase(
        cls,
        predicate: Token,
    ) -> str:
        """
        Reconstruct the predicate phrase while preserving auxiliaries
        and negation.

        Example:

            does not permit

        rather than only:

            permit
        """
        predicate_tokens = [
            child
            for child in predicate.children
            if child.dep_ in cls.AUXILIARY_DEPS
        ]

        predicate_tokens.append(predicate)

        predicate_tokens = sorted(
            predicate_tokens,
            key=lambda token: token.i,
        )

        return cls._tokens_to_text(predicate_tokens)

    @classmethod
    def _proposition_text(
        cls,
        predicate: Token,
        subject: str,
        complements: tuple[str, ...],
    ) -> str:
        """
        Construct a readable proposition from dependency-derived
        components.
        """
        parts: list[str] = []

        if subject:
            parts.append(subject)

        predicate_phrase = cls._predicate_phrase(predicate)

        if predicate_phrase:
            parts.append(predicate_phrase)

        parts.extend(
            complement
            for complement in complements
            if complement
        )

        return " ".join(
            part.strip()
            for part in parts
            if part.strip()
        )

    def _find_predicates(
        self,
        sentence: Any,
    ) -> list[Token]:
        """
        Find clause-level predicates.

        ROOT and coordinated verbal predicates are retained.

        Embedded xcomp/ccomp verbs remain part of their governing
        proposition instead of automatically becoming independent
        propositions.
        """
        predicates = [
            token
            for token in sentence
            if self._is_predicate_token(token)
        ]

        return sorted(
            predicates,
            key=lambda token: token.i,
        )

    def decompose(
        self,
        text: str,
    ) -> list[AtomicProposition]:
        """Decompose a legal claim into atomic propositions."""
        doc = self.parse(text)

        propositions: list[AtomicProposition] = []

        for sentence in doc.sents:
            predicates = self._find_predicates(sentence)

            for predicate in predicates:
                subject = self._find_subject(predicate)

                complements = self._predicate_complements(
                    predicate
                )

                proposition_text = self._proposition_text(
                    predicate=predicate,
                    subject=subject,
                    complements=complements,
                )

                if not proposition_text:
                    continue

                propositions.append(
                    AtomicProposition(
                        text=proposition_text,
                        subject=subject,
                        predicate=self._predicate_text(
                            predicate
                        ),
                        complements=complements,
                    )
                )

        return propositions


def decompose_claim(
    text: str,
    model_name: str = "en_core_web_sm",
) -> list[dict[str, Any]]:
    """Return JSON-serializable atomic propositions."""
    decomposer = ClaimDecomposer(
        model_name=model_name
    )

    return [
        proposition.as_dict()
        for proposition in decomposer.decompose(text)
    ]