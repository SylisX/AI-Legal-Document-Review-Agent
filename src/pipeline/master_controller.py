from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from sentence_transformers import SentenceTransformer

from src.decomposition.claim_decomposer import ClaimDecomposer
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
from src.reranking.cross_encoder_reranker import CrossEncoderReranker
from src.retrieval.scoped_search import (
    DEFAULT_MODEL,
    ScopedHybridRetriever,
)
from src.verification.groundedness_classifier import GroundednessClassifier
from src.verification.nli_verifier import NLIVerifier


def _make_in_memory_chunks(
    pdf_path: Path,
) -> tuple[str, list[dict[str, Any]], SentenceTransformer, Any]:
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

    # The existing chunker has a historical default document name.
    # Set the uploaded file name before assigning deterministic IDs.
    for chunk in chunks:
        chunk["document_name"] = document_name

    chunks = assign_chunk_ids(chunks, document_name=document_name)

    document_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    document_id = f"upload-{document_hash[:24]}"

    for chunk in chunks:
        chunk["document_id"] = document_id
        chunk["document_name"] = document_name

    embedding_model = SentenceTransformer(DEFAULT_MODEL)
    embeddings = embedding_model.encode(
        [chunk["text"] for chunk in chunks],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    return document_id, chunks, embedding_model, embeddings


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
) -> list[dict[str, str]]:
    """Build the same messages used for both sizing and generation."""
    evidence_payload = [
        {
            "evidence_id": item["chunk_id"],
            "text": item["text"],
        }
        for item in evidence
    ]

    user_prompt = (
        f"Question:\n{question}\n\n"
        "Supplied evidence (JSON):\n"
        f"{json.dumps(evidence_payload, ensure_ascii=False)}\n\n"
        "Return a JSON object with these fields:\n"
        "{"
        '"review_summary": string, '
        '"atomic_claims": [{"claim": string, '
        '"cited_evidence_ids": [string]}], '
        '"cited_evidence_ids": [string], '
        '"source_provenance": [{"claim_index": integer, '
        '"evidence_id": string, "source_clause_text": string, '
        '"verbatim_text": string}]'
        "}.\n"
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
    client: Any,
) -> tuple[LegalReview, list[dict[str, Any]]]:
    """Generate and validate the structured legal review."""
    messages = _build_review_messages(question, evidence)

    try:
        response = client.chat_completion(
            messages=messages,
            temperature=0,
            response_format={"type": "json_object"},
        )
    except Exception as error:
        raise classify_api_failure(error) from error

    payload = json.loads(_response_text(response))
    provenance = payload.pop("source_provenance", None)

    if not isinstance(provenance, list):
        raise ValueError("The API response is missing source_provenance.")

    review = LegalReview.model_validate(payload)
    return review, provenance


def _validate_review_citations(
    review: LegalReview,
    evidence: list[dict[str, Any]],
) -> None:
    """Reject evidence IDs the controller did not supply to the model."""
    supplied_ids = {item["chunk_id"] for item in evidence}
    claim_ids: set[str] = set()

    for claim in review.atomic_claims:
        claim_ids.update(claim.cited_evidence_ids)

    unknown_claim_ids = claim_ids - supplied_ids
    unknown_review_ids = set(review.cited_evidence_ids) - supplied_ids

    if unknown_claim_ids or unknown_review_ids:
        unknown = unknown_claim_ids | unknown_review_ids
        raise ValueError(
            "The review cited evidence that was not supplied: "
            f"{sorted(unknown)}"
        )

    if set(review.cited_evidence_ids) != claim_ids:
        raise ValueError(
            "Top-level cited_evidence_ids do not match the claim citations."
        )


def _find_unique_span(text: str, target: str, label: str) -> int:
    start = text.find(target)

    if start < 0:
        raise ValueError(f"{label} was not found exactly in its source.")

    if text.find(target, start + 1) >= 0:
        raise ValueError(
            f"{label} occurs more than once; its span is ambiguous."
        )

    return start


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

        clause_local_start = _find_unique_span(
            chunk_text, clause, "Source clause"
        )
        quote_local_start = _find_unique_span(
            clause, quote, "Verbatim quote"
        )

        clause_start = chunk_start + clause_local_start
        quote_start = clause_start + quote_local_start

        summaries.append(
            {
                "document_name": source["document_name"],
                "chunk_id": evidence_id,
                "chunk_start": chunk_start,
                "chunk_end": chunk_end,
                "chunk_text": chunk_text,
                "clause": clause,
                "clause_start": clause_start,
                "clause_end": clause_start + len(clause),
                "quote": quote,
                "quote_start": quote_start,
                "quote_end": quote_start + len(quote),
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
    device: str,
    retrieval_top_k: int,
    evidence_top_k: int,
    batch_size: int,
) -> dict[str, Any]:
    pipeline_started = time.perf_counter()
    latency_profile: dict[str, float] = {}

    if not question.strip():
        raise ValueError("Question must not be empty.")

    if retrieval_top_k < 1 or evidence_top_k < 1:
        raise ValueError("Retrieval and evidence top-k values must be positive.")

    # Validate API configuration before loading the local models.
    setup_started = time.perf_counter()
    client = create_llm_client()
    latency_profile["configuration"] = time.perf_counter() - setup_started

    ingestion_started = time.perf_counter()
    document_id, chunks, embedding_model, embeddings = (
        _make_in_memory_chunks(pdf_path)
    )
    latency_profile["pdf_ingestion_and_indexing"] = (
        time.perf_counter() - ingestion_started
    )

    retrieval_started = time.perf_counter()
    retriever = ScopedHybridRetriever(
        model_name=DEFAULT_MODEL,
        model=embedding_model,
        chunks=chunks,
        embeddings=embeddings,
    )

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

    # Restore original text so citations and offsets refer to source text,
    # not the whitespace-normalized retrieval copy.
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
    reranker = CrossEncoderReranker(device=device)
    scored = reranker.score_candidates(
        question,
        retrieved,
        batch_size=batch_size,
    )
    scored.sort(
        key=lambda item: -float(item["cross_encoder_score"])
    )

    evidence = scored[: min(evidence_top_k, len(scored))]
    evidence, _estimated_input_tokens = fit_evidence_to_budget(
        question,
        evidence,
        _build_review_messages,
    )
    latency_profile["cross_encoder_reranking"] = (
        time.perf_counter() - reranking_started
    )

    # Load local analysis components before making the API call, so their
    # initialization errors do not consume a generation request.
    verifier_setup_started = time.perf_counter()
    decomposer = ClaimDecomposer()
    verifier = NLIVerifier(device=device)
    classifier = GroundednessClassifier()
    latency_profile["verification_model_setup"] = (
        time.perf_counter() - verifier_setup_started
    )

    generation_started = time.perf_counter()
    review, provenance_records = _generate_review(
        question,
        evidence,
        client,
    )
    _validate_review_citations(review, evidence)
    provenance_summaries = _build_source_provenance(
        review,
        provenance_records,
        evidence,
    )
    latency_profile["generation_and_provenance"] = (
        time.perf_counter() - generation_started
    )

    verification_started = time.perf_counter()
    evidence_by_id = {item["chunk_id"]: item for item in evidence}
    verified_propositions: list[dict[str, Any]] = []
    decomposition_fallback_count = 0

    for claim in review.atomic_claims:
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
            # Keep the original claim visible and verifiable if the parser
            # cannot split a short or fragmentary generated claim.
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
                verifier.verify_pair(
                    premise=evidence_by_id[evidence_id]["text"],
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

    return {
        "phase": 13,
        "task": 1,
        "document_name": pdf_path.name,
        "document_id": document_id,
        "question": question,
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
        "review": review.model_dump(),
        "verified_propositions": verified_propositions,
        "_terminal_provenance_summaries": provenance_summaries,
        "evidence": [
            {
                "evidence_id": item["chunk_id"],
                "document_name": item["document_name"],
                "char_start": item.get("char_start"),
                "char_end": item.get("char_end"),
                "cross_encoder_score": float(item["cross_encoder_score"]),
                "text": item["text"],
            }
            for item in evidence
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Phase 13 master review controller."
    )
    parser.add_argument("--pdf-path", required=True)
    parser.add_argument("--question", required=True)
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
    print("Evidence IDs checked against supplied evidence: PASS")
    print("Claim decomposition and NLI verification: PASS")
    print(f"API provider: {result['generation_provider']}")
    print(f"API model: {result['generation_model']}")
    print(f"Document scope: {result['retrieval_scope']}")
    print(f"Cross-document results: {result['cross_document_results']}")
    print(f"Chunks indexed: {result['input_chunk_count']}")
    print(f"Candidates retrieved: {result['retrieved_candidate_count']}")
    print(f"Evidence supplied: {result['reranked_evidence_count']}")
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