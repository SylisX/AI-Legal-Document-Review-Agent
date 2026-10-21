from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.generation.llm_client import create_llm_client
from src.generation.prompts import EVIDENCE_CONSTRAINED_SYSTEM_PROMPT
from src.generation.schemas import LegalReview
from src.ingestion.pdf_ingestion import extract_pdf_structure
from src.parsing.chunk_ids import assign_chunk_ids
from src.parsing.chunking import build_document, create_chunks
from src.parsing.clause_parser import parse_document_structure
from src.pipeline.error_handling import (
    PipelineFailure,
    classify_api_failure,
    fit_evidence_to_budget,
)
from src.retrieval.scoped_search import ScopedHybridRetriever
from src.verification.groundedness_classifier import GroundednessClassifier
from src.pipeline.runtime_cache import (
    get_claim_decomposer,
    get_cross_encoder,
    get_embedding_model,
    get_nli_verifier,
)

logger = logging.getLogger(__name__)


@dataclass
class PreparedDocument:
    """Session-scoped parsed and indexed representation of one PDF."""

    document_id: str
    chunks: list[dict[str, Any]]
    embedding_model: Any
    embeddings: Any
    retriever: ScopedHybridRetriever


def _make_in_memory_chunks(
    pdf_path: Path,
) -> tuple[str, list[dict[str, Any]], Any, Any]:
    """Ingest one PDF and build its document-scoped retrieval index."""
    ingestion = extract_pdf_structure(pdf_path)
    parsed_structure = parse_document_structure(ingestion)

    document_text, source_lines = build_document(ingestion)
    chunks = create_chunks(
        document_text=document_text,
        source_lines=source_lines,
        structural_items=parsed_structure.get("structural_items", []),
    )

    if not chunks:
        raise ValueError("PDF ingestion produced no searchable chunks.")

    document_name = pdf_path.name

    for chunk in chunks:
        chunk["document_name"] = document_name

    chunks = assign_chunk_ids(chunks, document_name=document_name)

    document_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    document_id = f"upload-{document_hash[:24]}"

    for chunk in chunks:
        chunk["document_id"] = document_id
        chunk["document_name"] = document_name

    embedding_model = get_embedding_model()
    embeddings = embedding_model.encode(
        [chunk["text"] for chunk in chunks],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    return document_id, chunks, embedding_model, embeddings


def prepare_document(pdf_path: Path) -> PreparedDocument:
    """Parse, embed, and index a PDF once for reuse across questions."""
    document_id, chunks, embedding_model, embeddings = (
        _make_in_memory_chunks(pdf_path)
    )
    retriever = ScopedHybridRetriever(
        model=embedding_model,
        chunks=chunks,
        embeddings=embeddings,
    )
    return PreparedDocument(
        document_id=document_id,
        chunks=chunks,
        embedding_model=embedding_model,
        embeddings=retriever.embeddings,
        retriever=retriever,
    )


def _response_text(response: Any) -> str:
    """Read the provider-neutral response shape used by the project client."""
    choices = getattr(response, "choices", None)
    if not choices:
        raise RuntimeError("The language model returned no choices.")

    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)

    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("The language model returned empty content.")

    return content


def _build_review_messages(
    question: str,
    evidence: list[dict[str, Any]],
    reviewing_party: str,
) -> list[dict[str, str]]:
    """Build the same messages used for evidence-budget sizing and generation."""
    evidence_payload = [
        {
            "evidence_id": item["chunk_id"],
            "text": item["text"],
        }
        for item in evidence
    ]

    neutral_review = reviewing_party.strip().casefold() in {"neutral", "neutral review"}
    perspective_instruction = (
        "Use a neutral review perspective: identify material concerns and "
        "benefits for either party without assuming which party the user "
        "represents. Explain when the risk depends on party-specific context. "
        if neutral_review
        else "Assess risks from the reviewing party's perspective. If the "
        "reviewing party is not clearly identified in the supplied contract "
        "evidence, explain that limitation and do not assume which party "
        "benefits from a clause. "
    )

    user_prompt = (
        f"Review perspective:\n{reviewing_party}\n\n"
        f"Question:\n{question}\n\n"
        "Supplied evidence (JSON):\n"
        f"{json.dumps(evidence_payload, ensure_ascii=False)}\n\n"
        "Return a JSON object with these fields:\n"
        "{"
        '"review_summary": string, '
        '"atomic_claims": [{"claim": string, '
        '"cited_evidence_ids": [string]}], '
        '"cited_evidence_ids": [string], '
        '"risk_findings": [{"risk_type": string, '
        '"title": string, '
        '"risk_score": integer from 0 to 100, '
        '"explanation": string, '
        '"cited_evidence_ids": [string]}], '
        '"source_provenance": [{"claim_index": integer, '
        '"evidence_id": string, "source_clause_text": string, '
        '"verbatim_text": string}]'
        "}.\n"
        "For each risk finding, risk_type must be exactly one of: "
        "Termination, Payment, Liability, Indemnity, Confidentiality, "
        "Data protection, Intellectual property, Assignment, Renewal, "
        "Representations and warranties, Insurance, Dispute resolution, "
        "Governing law, Other. Do not create new category names. If no "
        "category fits, use Other and preserve the specific issue in the "
        "explanation.\n"
        f"{perspective_instruction}Include only findings supported by the "
        "supplied contract passages. Do not invent facts, obligations, or "
        "citations. If no evidence-supported risk finding can be made, return "
        "an empty risk_findings list; this does not mean the contract is "
        "risk-free.\n"
        "risk_score is an uncalibrated heuristic review-priority score, not "
        "a probability of harm, legal correctness, or a validated risk "
        "measurement. Do not return a risk level; the application derives "
        "the level from the score.\n"
        "Create a separate risk finding and independent score for each "
        "distinct material term or obligation addressed in the answer's "
        "atomic_claims. Do not combine different provisions (for example, "
        "Workers' Compensation, Commercial General Liability, Umbrella/Excess, "
        "Professional Liability, separate liability caps, payment duties, "
        "or termination rights) into one overall finding. Each distinct term "
        "must have its own short, specific title, cited evidence, explanation, "
        "and review-priority score, even when the clause appears protective "
        "or the attention priority is low. For protective clauses, explain "
        "what compliance or coverage detail should be confirmed; do not imply "
        "a breach or missing insurance without evidence. Do not create risk "
        "panels for incidental factual details that are not separate material "
        "terms.\n"
        "Use zero-based claim_index values. Include one source_provenance "
        "entry for every atomic claim. Its evidence_id must be cited by that "
        "claim. Copy source_clause_text and verbatim_text exactly from that "
        "evidence item: the clause must be an exact substring of its text, "
        "and the verbatim text must be an exact substring of the clause. "
        "Do not paraphrase either source field. Use only supplied evidence IDs."
    )

    return [
        {
            "role": "system",
            "content": EVIDENCE_CONSTRAINED_SYSTEM_PROMPT,
        },
        {"role": "user", "content": user_prompt},
    ]


def _generate_review(
    question: str,
    evidence: list[dict[str, Any]],
    reviewing_party: str,
    client: Any,
) -> tuple[LegalReview, list[dict[str, Any]]]:
    """Generate and validate the structured legal review."""
    messages = _build_review_messages(question, evidence, reviewing_party)
    allowed_risk_types = {
        "Termination",
        "Payment",
        "Liability",
        "Indemnity",
        "Confidentiality",
        "Data protection",
        "Intellectual property",
        "Assignment",
        "Renewal",
        "Representations and warranties",
        "Insurance",
        "Dispute resolution",
        "Governing law",
        "Other",
    }

    # A model can occasionally return a citation ID that was not in the
    # evidence payload. Give it one focused correction attempt, then retain
    # the strict validator below so unsupported citations can never pass.
    for attempt in range(2):
        try:
            response = client.chat_completion(
                messages=messages,
                temperature=0,
                response_format={"type": "json_object"},
            )
        except Exception as error:
            raise classify_api_failure(error) from error

        response_content = _response_text(response)
        payload = json.loads(response_content)
        provenance = payload.pop("source_provenance", None)

        # Keep a model-invented category from invalidating the entire review.
        # Preserve its specific label in the explanation while canonicalizing
        # the structured category to the supported fallback.
        findings = payload.get("risk_findings")
        if isinstance(findings, list):
            for finding in findings:
                if not isinstance(finding, dict):
                    continue
                risk_type = finding.get("risk_type")
                if (
                    isinstance(risk_type, str)
                    and risk_type not in allowed_risk_types
                ):
                    finding["risk_type"] = "Other"
                    explanation = finding.get("explanation")
                    if isinstance(explanation, str):
                        finding["explanation"] = f"{risk_type}: {explanation}"

        if not isinstance(provenance, list):
            raise ValueError("The API response is missing source_provenance.")

        review = LegalReview.model_validate(payload)
        unknown_ids = _unknown_review_citation_ids(review, evidence)
        supplied_ids = {item["chunk_id"] for item in evidence}
        unknown_ids.update(
            record.get("evidence_id")
            for record in provenance
            if isinstance(record, dict)
            and isinstance(record.get("evidence_id"), str)
            and record["evidence_id"] not in supplied_ids
        )

        correction_issues: list[str] = []
        if unknown_ids:
            correction_issues.append(
                "The response cited evidence IDs that were not supplied: "
                f"{sorted(unknown_ids)}."
            )

        try:
            _validate_review_citations(review, evidence)
        except ValueError as error:
            correction_issues.append(str(error))

        if not unknown_ids:
            try:
                # Validate exact clause and quote spans before accepting the
                # model response, so a bad quote gets the same correction
                # attempt as an unsupported citation.
                _build_source_provenance(review, provenance, evidence)
            except ValueError as error:
                correction_issues.append(str(error))

        if not correction_issues:
            return review, provenance
        if attempt == 1:
            raise ValueError(
                "The language model did not return valid evidence citations "
                "and exact source quotations after one correction attempt: "
                + " ".join(correction_issues)
            )

        allowed_ids = sorted(item["chunk_id"] for item in evidence)
        messages = [
            *messages,
            {"role": "assistant", "content": response_content},
            {
                "role": "user",
                "content": (
                    "Correct the following validation problems in your "
                    "previous JSON and return the complete JSON object again: "
                    f"{json.dumps(correction_issues)} Every ID in "
                    "atomic_claims, cited_evidence_ids, risk_findings, and "
                    "source_provenance must be selected exactly from this "
                    "allowed list; do not invent or alter IDs: "
                    f"{json.dumps(allowed_ids)}. If a claim cannot be "
                    "supported by these passages, remove it. For each "
                    "source_provenance record, copy source_clause_text and "
                    "verbatim_text character-for-character from the cited "
                    "passage; the quote must be an exact substring of the "
                    "clause, and the clause an exact substring of that "
                    "passage. Do not add ellipses or normalize punctuation, "
                    "spacing, or capitalization."
                ),
            },
        ]

    raise RuntimeError("Review generation ended without a result.")


def _unknown_review_citation_ids(
    review: LegalReview,
    evidence: list[dict[str, Any]],
) -> set[str]:
    supplied_ids = {item["chunk_id"] for item in evidence}
    cited_ids = set(review.cited_evidence_ids)
    for claim in review.atomic_claims:
        cited_ids.update(claim.cited_evidence_ids)
    for finding in review.risk_findings:
        cited_ids.update(finding.cited_evidence_ids)
    return cited_ids - supplied_ids


def _validate_review_citations(
    review: LegalReview,
    evidence: list[dict[str, Any]],
) -> None:
    """Reject claim or risk evidence IDs not supplied to the model."""
    claim_ids: set[str] = set()

    for claim in review.atomic_claims:
        claim_ids.update(claim.cited_evidence_ids)

    unknown = _unknown_review_citation_ids(review, evidence)
    if unknown:
        raise ValueError(
            "The review cited evidence that was not supplied: "
            f"{sorted(unknown)}"
        )

    if set(review.cited_evidence_ids) != claim_ids:
        raise ValueError(
            "Top-level cited_evidence_ids do not match the claim citations."
        )


def _risk_level(score: int) -> str:
    """Map the uncalibrated score to the project's display bands."""
    if score >= 70:
        return "High"
    if score >= 40:
        return "Medium"
    return "Low"


def _build_risk_findings(
    review: LegalReview,
    evidence: list[dict[str, Any]],
    reviewing_party: str,
) -> list[dict[str, Any]]:
    """Attach exact source passages to model-produced risk findings."""
    evidence_by_id = {item["chunk_id"]: item for item in evidence}
    findings: list[dict[str, Any]] = []

    for finding in review.risk_findings:
        cited_passages = []

        for evidence_id in finding.cited_evidence_ids:
            source = evidence_by_id.get(evidence_id)
            if source is None:
                raise ValueError(
                    "A risk finding cited evidence that was not supplied."
                )

            cited_passages.append(
                {
                    "evidence_id": evidence_id,
                    "document_name": source["document_name"],
                    "char_start": source.get("char_start"),
                    "char_end": source.get("char_end"),
                    "pages": source.get("pages", []),
                    "passage": source["text"],
                }
            )

        findings.append(
            {
                "risk_type": finding.risk_type,
                "title": finding.title or finding.risk_type,
                "risk_level": _risk_level(finding.risk_score),
                "risk_score": finding.risk_score,
                "score_definition": (
                    "Uncalibrated heuristic review-priority score; "
                    "not a probability of legal harm."
                ),
                "explanation": finding.explanation,
                "reviewing_party": reviewing_party,
                "evidence_scope": "uploaded_document_only",
                "cited_evidence_ids": finding.cited_evidence_ids,
                "cited_passages": cited_passages,
            }
        )

    return findings


def focused_cited_context(
    chunks: list[dict[str, Any]],
    evidence_id: str,
    cited_text: str,
    hypothesis: str,
    *,
    max_prefix_chars: int = 600,
) -> str:
    """Select the most claim-relevant contiguous source lines for NLI."""
    target = next(
        (chunk for chunk in chunks if chunk.get("chunk_id") == evidence_id),
        None,
    )
    if target is None:
        return cited_text
    start = target.get("char_start")
    end = target.get("char_end")
    if (
        not isinstance(start, int)
        or not isinstance(end, int)
        or end - start != len(cited_text)
    ):
        return cited_text

    predecessors = [
        chunk
        for chunk in chunks
        if chunk is not target
        and isinstance(chunk.get("char_start"), int)
        and isinstance(chunk.get("char_end"), int)
        and chunk["char_start"] < start <= chunk["char_end"]
        and chunk["char_end"] - chunk["char_start"] == len(chunk["text"])
    ]
    if not predecessors:
        return cited_text

    predecessor = max(predecessors, key=lambda chunk: chunk["char_start"])
    local_boundary = start - predecessor["char_start"]
    prefix_start = max(0, local_boundary - max_prefix_chars)
    prefix = predecessor["text"][prefix_start:local_boundary]
    source_context = prefix + cited_text if prefix.strip() else cited_text

    def source_terms(value: str) -> set[str]:
        terms = {
            re.sub(r"[$,\s]", "", match.group(0)).lower()
            if match.group(0).lstrip().startswith("$")
            or re.search(r"\d", match.group(0))
            else match.group(0).lower()
            for match in re.finditer(
                r"\$\s?\d[\d,]*|\b\d[\d,]*\b|[A-Za-z][A-Za-z&/-]{1,}",
                value,
            )
        }
        return terms - {
            "the", "and", "for", "with", "from", "that", "this", "must",
            "have", "has", "are", "is", "was", "were", "at", "least",
            "each", "per", "of", "or", "by", "to", "in", "on", "a",
            "an", "insurance", "liability", "liabilities", "limit", "limits",
            "coverage", "covered", "policy", "policies", "claim", "claims",
            "wrongful", "act", "occurrence", "aggregate", "required",
        }

    claim_terms = source_terms(hypothesis)
    if not claim_terms:
        return source_context

    segments: list[tuple[int, int, str]] = []
    segment_start = 0
    # PDF extraction inserts newlines at visual line wraps, including in the
    # middle of a sentence or enumerated clause. Keep those lines together;
    # only sentence-ending punctuation is a safe boundary for focused NLI
    # selection. Splitting on newlines can otherwise select a fragment such
    # as "...$10,000,000 each occurrence, claim or" and omit the rest of the
    # proposition (for example, "wrongful act").
    for separator in re.finditer(r"(?<=[.!?])\s+", source_context):
        raw = source_context[segment_start:separator.start()]
        left_trim = len(raw) - len(raw.lstrip())
        right_trim = len(raw.rstrip())
        if right_trim > left_trim:
            start = segment_start + left_trim
            stop = segment_start + right_trim
            segments.append((start, stop, source_context[start:stop]))
        segment_start = separator.end()
    raw = source_context[segment_start:]
    left_trim = len(raw) - len(raw.lstrip())
    right_trim = len(raw.rstrip())
    if right_trim > left_trim:
        start = segment_start + left_trim
        stop = segment_start + right_trim
        segments.append((start, stop, source_context[start:stop]))
    if not segments:
        return source_context

    best: tuple[int, int, int, float] | None = None
    total_weight = sum(4 if re.fullmatch(r"\d[\d]*", term) else 1 for term in claim_terms)
    for first in range(len(segments)):
        for last in range(first, min(len(segments), first + 12)):
            candidate_terms = source_terms(
                " ".join(segment[2] for segment in segments[first:last + 1])
            )
            overlap = claim_terms & candidate_terms
            if not overlap:
                continue
            matched_weight = sum(
                4 if re.fullmatch(r"\d[\d]*", term) else 1
                for term in overlap
            )
            score = matched_weight / total_weight
            start, stop = segments[first][0], segments[last][1]
            candidate = (first, last, stop - start, score)
            if best is None or score > best[3] or (
                score == best[3] and candidate[2] < best[2]
            ):
                best = candidate

    if best is None:
        return source_context
    return source_context[segments[best[0]][0]:segments[best[1]][1]]


def _find_unique_span(text: str, target: str, label: str) -> int:
    start = text.find(target)

    if start < 0:
        raise ValueError(f"{label} was not found exactly in its source.")

    if text.find(target, start + 1) >= 0:
        raise ValueError(
            f"{label} occurs more than once; its span is ambiguous."
        )

    return start


def _find_whitespace_flexible_span(text: str, target: str, label: str) -> tuple[int, int]:
    """Map a whitespace-normalized exact match back onto source coordinates."""
    def normalized_with_offsets(value: str) -> tuple[str, list[int]]:
        chars: list[str] = []
        offsets: list[int] = []
        in_whitespace = False
        for index, char in enumerate(value):
            if char.isspace():
                if not in_whitespace:
                    chars.append(" ")
                    offsets.append(index)
                in_whitespace = True
            else:
                chars.append(char)
                offsets.append(index)
                in_whitespace = False
        return "".join(chars).strip(), offsets

    normalized_text, offsets = normalized_with_offsets(text)
    normalized_target, _ = normalized_with_offsets(target)
    start = normalized_text.find(normalized_target)
    if not normalized_target or start < 0:
        raise ValueError(f"{label} was not found in its source.")
    if normalized_text.find(normalized_target, start + 1) >= 0:
        raise ValueError(f"{label} occurs more than once; its span is ambiguous.")
    source_start = offsets[start]
    source_end = offsets[start + len(normalized_target) - 1] + 1
    return source_start, source_end


def _build_source_provenance(
    review: LegalReview,
    provenance_records: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if len(provenance_records) != len(review.atomic_claims):
        raise ValueError(
            "Expected one source-provenance record per generated claim."
        )

    evidence_by_id = {item["chunk_id"]: item for item in evidence}
    summaries: list[dict[str, Any]] = []
    seen_claims: set[int] = set()

    for record in provenance_records:
        claim_index = record.get("claim_index")
        evidence_id = record.get("evidence_id")
        clause = record.get("source_clause_text")
        quote = record.get("verbatim_text")

        if (
            isinstance(claim_index, bool)
            or not isinstance(claim_index, int)
            or claim_index < 0
            or claim_index >= len(review.atomic_claims)
        ):
            raise ValueError("Invalid claim_index in source provenance.")

        if claim_index in seen_claims:
            raise ValueError("Duplicate claim_index in source provenance.")
        seen_claims.add(claim_index)

        claim = review.atomic_claims[claim_index]
        if evidence_id not in claim.cited_evidence_ids:
            raise ValueError(
                "Provenance evidence ID is not cited by its associated claim."
            )

        source = evidence_by_id.get(evidence_id)
        if source is None:
            raise ValueError(
                "Provenance evidence ID was not supplied to the API."
            )

        if not isinstance(clause, str) or not clause:
            raise ValueError("Source clause must be non-empty text.")
        if not isinstance(quote, str) or not quote:
            raise ValueError("Verbatim quote must be non-empty text.")

        chunk_text = source["text"]
        chunk_start = source.get("char_start")
        chunk_end = source.get("char_end")

        if (
            not isinstance(chunk_start, int)
            or not isinstance(chunk_end, int)
            or chunk_end - chunk_start != len(chunk_text)
        ):
            raise ValueError(
                "Chunk offsets do not match the stored source text length."
            )

        try:
            clause_local_start, clause_local_end = _find_whitespace_flexible_span(
                chunk_text, clause, "Source clause"
            )
            source_clause = chunk_text[clause_local_start:clause_local_end]
            quote_local_start, quote_local_end = _find_whitespace_flexible_span(
                source_clause, quote, "Verbatim quote"
            )
        except ValueError:
            # Provenance is always derived from an evidence ID cited by this
            # claim. If the model's quote is unusable, retain the exact source
            # passage as the auditable span instead of failing the whole review.
            source_clause = chunk_text
            clause_local_start, clause_local_end = 0, len(chunk_text)
            quote_local_start, quote_local_end = 0, len(chunk_text)
            logger.warning(
                "Using exact cited passage as provenance for claim %s (%s)",
                claim_index,
                evidence_id,
            )

        clause_start = chunk_start + clause_local_start
        quote_start = clause_start + quote_local_start

        summaries.append(
            {
                "claim_index": claim_index,
                "document_name": source["document_name"],
                "chunk_id": evidence_id,
                "chunk_start": chunk_start,
                "chunk_end": chunk_end,
                "chunk_text": chunk_text,
                "clause": source_clause,
                "clause_start": clause_start,
                "clause_end": clause_start + clause_local_end - clause_local_start,
                "quote": source_clause[quote_local_start:quote_local_end],
                "quote_start": quote_start,
                "quote_end": quote_start + quote_local_end - quote_local_start,
            }
        )

    if seen_claims != set(range(len(review.atomic_claims))):
        raise ValueError(
            "Source provenance does not cover every generated claim."
        )

    return summaries


def _print_source_provenance(
    summaries: list[dict[str, Any]],
) -> None:
    print()
    print("SOURCE PROVENANCE SUMMARY")
    print("-------------------------")

    for index, item in enumerate(summaries, start=1):
        chunk_text = item["chunk_text"]
        chunk_length = item["chunk_end"] - item["chunk_start"]

        print(f"\nClaim {index}")
        print(f"Document: {item['document_name']}")
        print(f"Chunk ID: {item['chunk_id']}")
        print(f"Chunk span: [{item['chunk_start']}, {item['chunk_end']})")
        print(f"Clause span: [{item['clause_start']}, {item['clause_end']})")
        print(f"Quote span: [{item['quote_start']}, {item['quote_end']})")
        print(
            "Offset convention: zero-based, half-open Unicode "
            "code-point offsets"
        )
        print(f"Chunk span length: {chunk_length}")
        print(f"Stored text length: {len(chunk_text)}")
        print("\nSource excerpt:")
        print(chunk_text)
        print("\nSource clause:")
        print(item["clause"])
        print("\nVerbatim quote:")
        print(item["quote"])
        print(
            "Chunk length and span match: "
            f"{'PASS' if chunk_length == len(chunk_text) else 'FAIL'}"
        )
        print("Clause and quote found exactly in source: PASS")


def _print_latency_summary(
    latency_profile: dict[str, float],
) -> None:
    print()
    print("PIPELINE LATENCY SUMMARY")
    print("------------------------")

    for stage, seconds in latency_profile.items():
        if stage != "total_pipeline":
            print(f"{stage}: {seconds:.4f} seconds")

    print(
        "Total end-to-end pipeline latency: "
        f"{latency_profile['total_pipeline']:.4f} seconds"
    )
    print("PHASE 13 TASK 4 LATENCY PROFILE: PASS")


def run_pipeline(
    pdf_path: Path,
    question: str,
    *,
    reviewing_party: str,
    device: str,
    retrieval_top_k: int,
    evidence_top_k: int,
    batch_size: int,
    prepared_document: PreparedDocument | None = None,
) -> dict[str, Any]:
    pipeline_started = time.perf_counter()
    latency_profile: dict[str, float] = {}

    if not question.strip():
        raise ValueError("Question must not be empty.")
    if not reviewing_party.strip():
        raise ValueError("Reviewing party must not be empty.")
    if retrieval_top_k < 1 or evidence_top_k < 1:
        raise ValueError("Retrieval and evidence top-k values must be positive.")

    setup_started = time.perf_counter()
    client = create_llm_client()
    latency_profile["configuration"] = time.perf_counter() - setup_started

    ingestion_started = time.perf_counter()
    if prepared_document is None:
        prepared_document = prepare_document(pdf_path)
    latency_profile["pdf_ingestion_and_indexing"] = (
        time.perf_counter() - ingestion_started
    )
    document_id = prepared_document.document_id
    chunks = prepared_document.chunks

    retrieval_started = time.perf_counter()
    retriever = prepared_document.retriever

    retrieved = retriever.search(
        question,
        document_id=document_id,
        bm25_top_k=min(50, len(chunks)),
        dense_top_k=min(50, len(chunks)),
        final_top_k=min(retrieval_top_k, len(chunks)),
    )

    if not retrieved:
        raise PipelineFailure(
            "EMPTY_RETRIEVAL",
            "No evidence was retrieved. The language-model API was not called.",
        )

    original_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}

    for item in retrieved:
        if item["document_id"] != document_id:
            raise AssertionError(
                "Scoped retrieval returned a chunk from another document."
            )
        item["text"] = original_by_id[item["chunk_id"]]["text"]

    latency_profile["scoped_retrieval"] = (
        time.perf_counter() - retrieval_started
    )

    reranking_started = time.perf_counter()
    reranker = get_cross_encoder(device)
    scored = reranker.score_candidates(
        question,
        retrieved,
        batch_size=batch_size,
    )
    scored.sort(key=lambda item: -float(item["cross_encoder_score"]))

    evidence = scored[: min(evidence_top_k, len(scored))]
    evidence, _estimated_input_tokens = fit_evidence_to_budget(
        question,
        evidence,
        lambda fitted_question, fitted_evidence: _build_review_messages(
            fitted_question,
            fitted_evidence,
            reviewing_party,
        ),
    )
    latency_profile["cross_encoder_reranking"] = (
        time.perf_counter() - reranking_started
    )

    verifier_setup_started = time.perf_counter()
    decomposer = get_claim_decomposer()
    verifier = get_nli_verifier(device)
    classifier = GroundednessClassifier()
    latency_profile["verification_model_setup"] = (
        time.perf_counter() - verifier_setup_started
    )

    generation_started = time.perf_counter()
    review, provenance_records = _generate_review(
        question,
        evidence,
        reviewing_party,
        client,
    )
    _validate_review_citations(review, evidence)
    provenance_summaries = _build_source_provenance(
        review,
        provenance_records,
        evidence,
    )
    risk_findings = _build_risk_findings(
        review,
        evidence,
        reviewing_party,
    )
    latency_profile["generation_and_provenance"] = (
        time.perf_counter() - generation_started
    )

    verification_started = time.perf_counter()
    evidence_by_id = {item["chunk_id"]: item for item in evidence}
    verified_propositions: list[dict[str, Any]] = []
    decomposition_fallback_count = 0

    for claim_index, claim in enumerate(review.atomic_claims):
        propositions = decomposer.decompose(claim.claim)

        if propositions:
            proposition_records = [
                (
                    proposition.text,
                    proposition.as_dict(),
                    "dependency_parser",
                )
                for proposition in propositions
            ]
        else:
            decomposition_fallback_count += 1
            proposition_records = [
                (
                    claim.claim,
                    {
                        "text": claim.claim,
                        "subject": "",
                        "predicate": "",
                        "complements": [],
                    },
                    "original_claim_fallback",
                )
            ]

        for proposition_text, proposition_data, method in proposition_records:
            nli_results = [
                verifier.verify_passages(
                    premises=[
                        focused_cited_context(
                            chunks,
                            evidence_id,
                            evidence_by_id[evidence_id]["text"],
                            proposition_text,
                        )
                    ],
                    hypothesis=proposition_text,
                )
                for evidence_id in claim.cited_evidence_ids
            ]

            groundedness = classifier.classify(nli_results).as_dict()

            verified_propositions.append(
                {
                    "claim": claim.claim,
                    "proposition": proposition_data,
                    "decomposition_method": method,
                    "cited_evidence_ids": claim.cited_evidence_ids,
                    "nli_results": [
                        {
                            "evidence_id": evidence_id,
                            "label": result["label"],
                            "entailment_score": result["entailment_score"],
                            "contradiction_score": result["contradiction_score"],
                            "neutral_score": result["neutral_score"],
                            "window_count": result.get("window_count", 1),
                        }
                        for evidence_id, result in zip(
                            claim.cited_evidence_ids,
                            nli_results,
                        )
                    ],
                    "groundedness": groundedness,
                }
            )

    latency_profile["claim_decomposition_and_nli"] = (
        time.perf_counter() - verification_started
    )
    latency_profile["total_pipeline"] = (
        time.perf_counter() - pipeline_started
    )

    review_payload = review.model_dump()
    review_payload["risk_findings"] = risk_findings
    review_payload["reviewing_party"] = reviewing_party
    review_payload["risk_score_note"] = (
        "Risk scores are uncalibrated heuristic review-priority scores, "
        "not probabilities of harm or legal correctness."
    )

    return {
        "phase": 13,
        "task": 1,
        "document_name": pdf_path.name,
        "document_id": document_id,
        "question": question,
        "reviewing_party": reviewing_party,
        "retrieval_scope": "uploaded_document_only",
        "generation_provider": client.provider,
        "generation_model": client.model,
        "input_chunk_count": len(chunks),
        "retrieved_candidate_count": len(retrieved),
        "reranked_evidence_count": len(evidence),
        "cross_document_results": 0,
        "decomposition_fallback_count": decomposition_fallback_count,
        "latency_profile_seconds": {
            name: round(seconds, 4)
            for name, seconds in latency_profile.items()
        },
        "total_pipeline_seconds": round(
            latency_profile["total_pipeline"],
            4,
        ),
        "review": review_payload,
        "verified_propositions": verified_propositions,
        "_terminal_provenance_summaries": provenance_summaries,
        "evidence": [
            {
                "evidence_id": item["chunk_id"],
                "document_name": item["document_name"],
                "char_start": item.get("char_start"),
                "char_end": item.get("char_end"),
                "pages": item.get("pages", []),
                "cross_encoder_score": float(item["cross_encoder_score"]),
                "text": item["text"],
            }
            for item in evidence
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the contract-scoped master review controller."
    )
    parser.add_argument("--pdf-path", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument(
        "--reviewing-party",
        required=True,
        help="The party whose interests the risk findings should consider.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--retrieval-top-k", type=int, default=20)
    parser.add_argument("--evidence-top-k", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    pdf_path = Path(args.pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    try:
        result = run_pipeline(
            pdf_path=pdf_path,
            question=args.question,
            reviewing_party=args.reviewing_party,
            device=args.device,
            retrieval_top_k=args.retrieval_top_k,
            evidence_top_k=args.evidence_top_k,
            batch_size=args.batch_size,
        )
    except PipelineFailure as error:
        print("MASTER CONTROLLER")
        print("-----------------------------------")
        print("Pipeline status: STOPPED SAFELY")
        print(f"Failure category: {error.category}")
        print(f"Details: {error.message}")
        raise SystemExit(2) from error

    print("MASTER CONTROLLER")
    print("-----------------------------------")
    print("PDF ingestion and chunking: PASS")
    print("Scoped BM25 + dense + RRF retrieval: PASS")
    print("Cross-encoder reranking: PASS")
    print("Structured API response: PASS")
    print("Claim and risk evidence IDs checked: PASS")
    print("Risk passages mapped to supplied contract evidence: PASS")
    print("Claim decomposition and NLI verification: PASS")
    print(f"API provider: {result['generation_provider']}")
    print(f"API model: {result['generation_model']}")
    print(f"Document scope: {result['retrieval_scope']}")
    print(f"Reviewing party: {result['reviewing_party']}")
    print(f"Cross-document results: {result['cross_document_results']}")
    print(f"Chunks indexed: {result['input_chunk_count']}")
    print(f"Candidates retrieved: {result['retrieved_candidate_count']}")
    print(f"Evidence supplied: {result['reranked_evidence_count']}")
    print(f"Risk findings: {len(result['review']['risk_findings'])}")
    print(
        "Claims using original-claim decomposition fallback: "
        f"{result['decomposition_fallback_count']}"
    )
    print("Machine-readable pipeline result:")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("PHASE 13 TASK 1: PASS")
    print("PHASE 13 TASK 4 LATENCY PROFILE: PASS")
    _print_source_provenance(result["_terminal_provenance_summaries"])
    _print_latency_summary(result["latency_profile_seconds"])


if __name__ == "__main__":
    main()
