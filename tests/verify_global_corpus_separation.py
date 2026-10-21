"""Focused regression check for the separate Global Corpus comparison path."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

# The API imports the parser module at import time, and that module loads its
# tokenizer globally. Stub only that parser dependency: these route checks
# replace prepare_document/run_pipeline and do not exercise PDF parsing.
chunking_stub = types.ModuleType("src.parsing.chunking")
chunking_stub.build_document = lambda *_args, **_kwargs: ("", [])
chunking_stub.create_chunks = lambda *_args, **_kwargs: []
sys.modules["src.parsing.chunking"] = chunking_stub

from api import main as api
from src.retrieval.global_corpus import GlobalCorpusRetriever


class FixedEmbeddingModel:
    def __init__(self, dimensions: int = 2):
        self.dimensions = dimensions

    def encode(self, texts, **_kwargs):
        vector = np.zeros((1, self.dimensions), dtype=np.float32)
        vector[0, 0] = 1.0
        return np.tile(vector, (len(texts), 1))


class FixedVerifier:
    def verify_passages(self, *, premises, hypothesis):
        assert premises == ["Vendor shall maintain $500,000 coverage."]
        assert hypothesis == "Vendor shall maintain $500,000 coverage."
        return {"groundedness": "Supported", "entailment_score": 0.99}


def _review_result() -> dict:
    return {
        "phase": 18,
        "task": 2,
        "document_name": "uploaded.pdf",
        "document_id": "uploaded-contract",
        "question": "Find insurance limits",
        "reviewing_party": "Neutral review",
        "retrieval_scope": "document",
        "generation_provider": "test",
        "generation_model": "test",
        "input_chunk_count": 1,
        "retrieved_candidate_count": 1,
        "reranked_evidence_count": 1,
        "cross_document_results": 0,
        "decomposition_fallback_count": 0,
        "latency_profile_seconds": {},
        "total_pipeline_seconds": 0.01,
        "review": {
            "review_summary": "The uploaded contract requires coverage.",
            "atomic_claims": [
                {
                    "claim": "Vendor shall maintain $500,000 coverage.",
                    "cited_evidence_ids": ["uploaded-evidence"],
                }
            ],
            "cited_evidence_ids": ["uploaded-evidence"],
            "risk_findings": [],
            "reviewing_party": "Neutral review",
            "risk_score_note": "Heuristic only.",
        },
        "verified_propositions": [],
        "evidence": [
            {
                "evidence_id": "uploaded-evidence",
                "document_name": "uploaded.pdf",
                "text": "Vendor shall maintain $500,000 coverage.",
                "pages": [],
            }
        ],
    }


def main() -> None:
    chunks = [
        {
            "chunk_id": "global-a-p0-c1",
            "document_id": "global-contract-a",
            "paragraph_index": 0,
            "text": "Vendor shall maintain workers compensation coverage with limits of $500,000.",
        },
        {
            "chunk_id": "global-b-p3-c2",
            "document_id": "global-contract-b",
            "paragraph_index": 3,
            "text": "Workers compensation coverage shall be maintained by Vendor, with $1,000,000 limits.",
        },
        {
            "chunk_id": "global-c-p4-c1",
            "document_id": "global-contract-c",
            "paragraph_index": 4,
            "text": "The parties must protect confidential information received during the term.",
        },
    ]
    retriever = GlobalCorpusRetriever(
        chunks=chunks,
        embeddings=np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32),
        model=FixedEmbeddingModel(),
        document_titles={"global-contract-a": "Corpus Agreement A", "global-contract-b": "Corpus Agreement B"},
    )
    result = retriever.search("workers compensation coverage limits", top_k=2)
    assert len(result["examples"]) == 2
    assert len({item["document_id"] for item in result["examples"]}) == 2
    assert result["contract_evidence"] is False
    assert result["used_for_contract_claims_or_verification"] is False
    assert not {"review", "risk_findings", "verified_propositions"}.intersection(result)

    saved_index = GlobalCorpusRetriever(model=FixedEmbeddingModel(dimensions=768))
    saved_result = saved_index.search("workers compensation limits", top_k=5)
    assert saved_result["corpus"]["document_count"] == 77
    assert saved_result["corpus"]["chunk_count"] == 2663
    assert len(saved_result["examples"]) == 5
    assert all(item["document_title"] for item in saved_result["examples"])

    session_id = "global-separation-regression"
    session = api.ReviewSession(
        filename="uploaded.pdf",
        pdf_bytes=b"%PDF-test",
        last_review={"existing": "contract review"},
        review_evidence={
            "uploaded-evidence": {
                "evidence_id": "uploaded-evidence",
                "document_name": "uploaded.pdf",
                "text": "Vendor shall maintain $500,000 coverage.",
            }
        },
    )
    previous = api._sessions.get(session_id)
    api._sessions[session_id] = session
    try:
        with patch.object(api, "get_global_corpus_retriever", return_value=retriever):
            global_response = api.compare_global_corpus(
                api.GlobalCorpusComparisonRequest(question="workers compensation limits", top_k=2)
            )
        assert global_response["mode"] == "global_corpus_reference"
        assert session.last_review == {"existing": "contract review"}
        assert set(session.review_evidence) == {"uploaded-evidence"}

        session.prepared_document = SimpleNamespace(chunks=[])
        with patch.object(api, "run_pipeline", return_value=_review_result()), patch.object(
            api, "runtime_cache_status", return_value={}
        ):
            review_response = api.review_contract(
                api.ReviewRequest(
                    session_id=session_id,
                    question="Find insurance limits",
                    reviewing_party="Neutral review",
                )
            )
        assert review_response.review.atomic_claims[0].cited_evidence_ids == ["uploaded-evidence"]
        assert review_response.reviewing_party == "Neutral review"

        with patch.object(api, "get_nli_verifier", return_value=FixedVerifier()):
            verified = api.verify_claims(
                api.VerifyRequest(
                    session_id=session_id,
                    claims=[
                        api.ClaimToVerify(
                            claim="Vendor shall maintain $500,000 coverage.",
                            evidence_ids=["uploaded-evidence"],
                        )
                    ],
                )
            )
        assert verified["results"][0]["comparisons"][0]["evidence_id"] == "uploaded-evidence"
        assert verified["results"][0]["comparisons"][0]["groundedness"] == "Supported"
        print("GLOBAL CORPUS SEPARATION: PASS")
        print("Scoped /review and session-bound /verify remain on uploaded evidence: PASS")
    finally:
        if previous is None:
            api._sessions.pop(session_id, None)
        else:
            api._sessions[session_id] = previous


if __name__ == "__main__":
    main()
