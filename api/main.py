from __future__ import annotations

import asyncio
import json
import logging
import re
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock, RLock
from typing import Annotated, Any, Literal
from fastapi.staticfiles import StaticFiles

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from src.pipeline.error_handling import PipelineFailure
from src.pipeline.master_controller import (
    PreparedDocument,
    focused_cited_context,
    prepare_document,
    run_pipeline,
)
from src.pipeline.runtime_cache import get_nli_verifier, runtime_cache_status
from src.generation.llm_client import create_llm_client
from src.retrieval.global_corpus import get_global_corpus_retriever


logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
SESSION_TTL_SECONDS = 30 * 60
ALLOWED_DEVICES = {"cpu", "cuda"}


@dataclass
class ReviewSession:
    filename: str
    pdf_bytes: bytes
    created_at: float = field(default_factory=time.time)
    last_accessed_at: float = field(default_factory=time.time)
    last_review: dict[str, Any] | None = None
    review_evidence: dict[str, dict[str, Any]] = field(default_factory=dict)
    review_provenance: list[dict[str, Any]] = field(default_factory=list)
    prepared_document: PreparedDocument | None = None


_sessions: dict[str, ReviewSession] = {}
_sessions_lock = RLock()

# The pipeline loads large local models. Serialize runs to limit memory use
# and avoid overlapping requests on a single local development server.
_pipeline_lock = Lock()


class UploadResponse(BaseModel):
    session_id: str
    filename: str
    bytes_received: int
    expires_in_seconds: int
    message: str


class ReviewRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    question: str = Field(min_length=1, max_length=4000)
    device: str = Field(default="cpu", pattern="^(cpu|cuda)$")
    retrieval_top_k: int = Field(default=20, ge=1, le=50)
    evidence_top_k: int = Field(default=5, ge=1, le=10)
    batch_size: int = Field(default=16, ge=1, le=64)
    reviewing_party: str = Field(
        min_length=1,
        max_length=200,
        description="Party represented, or 'Neutral review' for a balanced perspective.",
    )


class EvidenceReference(BaseModel):
    evidence_id: str = Field(min_length=1, max_length=200)


class ClaimToVerify(BaseModel):
    claim: str = Field(min_length=1, max_length=4000)
    evidence_ids: list[str] = Field(min_length=1, max_length=5)


class VerifyRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    claims: list[ClaimToVerify] = Field(min_length=1, max_length=50)


class GlobalCorpusComparisonRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=10)


class AtomicClaimResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str
    cited_evidence_ids: list[str]


class CitedPassageResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    document_name: str
    char_start: int | None = None
    char_end: int | None = None
    pages: list[int] = Field(default_factory=list)
    passage: str


class RiskFindingResponse(BaseModel):
    """Party-specific heuristic risk finding with source-linked evidence."""

    model_config = ConfigDict(extra="forbid")

    risk_type: str
    title: str
    risk_level: Literal["High", "Medium", "Low"]
    risk_score: int = Field(ge=0, le=100)
    score_definition: str
    explanation: str
    reviewing_party: str
    evidence_scope: Literal["uploaded_document_only"]
    cited_evidence_ids: list[str]
    cited_passages: list[CitedPassageResponse]


class ReviewContentResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    review_summary: str
    atomic_claims: list[AtomicClaimResponse]
    cited_evidence_ids: list[str]
    risk_findings: list[RiskFindingResponse]
    reviewing_party: str
    risk_score_note: str


class ReviewResponse(BaseModel):
    phase: int
    task: int
    document_name: str
    document_id: str
    question: str
    reviewing_party: str
    retrieval_scope: str
    generation_provider: str
    generation_model: str
    input_chunk_count: int
    retrieved_candidate_count: int
    reranked_evidence_count: int
    cross_document_results: int
    decomposition_fallback_count: int
    latency_profile_seconds: dict[str, float]
    total_pipeline_seconds: float
    document_cache_hit: bool
    model_cache_hits_before_request: dict[str, bool]
    total_request_seconds: float
    review: ReviewContentResponse
    verified_propositions: list[dict[str, Any]]
    evidence: list[dict[str, Any]]


def _purge_expired_sessions() -> None:
    now = time.time()
    with _sessions_lock:
        expired = [
            session_id
            for session_id, session in _sessions.items()
            if now - session.last_accessed_at > SESSION_TTL_SECONDS
        ]
        for session_id in expired:
            del _sessions[session_id]


async def _session_cleanup_loop() -> None:
    while True:
        await asyncio.sleep(60)
        _purge_expired_sessions()


@asynccontextmanager
async def lifespan(_: FastAPI):
    cleanup_task = asyncio.create_task(_session_cleanup_loop())
    try:
        yield
    finally:
        cleanup_task.cancel()
        try:
            await cleanup_task
        except asyncio.CancelledError:
            pass
        with _sessions_lock:
            _sessions.clear()


app = FastAPI(
    title="EGLR-HV Review API",
    description=(
        "Local API for contract-scoped review, automated evidence-claim "
        "verification, and a separate non-evidentiary global-corpus comparison. "
        "NLI results are support signals, not legal judgments."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


def _get_session(session_id: str) -> ReviewSession:
    _purge_expired_sessions()
    with _sessions_lock:
        session = _sessions.get(session_id)
        if session is None:
            raise HTTPException(
                status_code=404,
                detail="Review session not found or expired.",
            )
        session.last_accessed_at = time.time()
        return session


def _safe_pdf_filename(filename: str | None) -> str:
    raw_name = (filename or "contract.pdf").replace("\\", "/").split("/")[-1]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name).strip("._")
    if not cleaned:
        cleaned = "contract.pdf"
    if not cleaned.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Only PDF files are accepted.")
    return cleaned


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "EGLR-HV Review API"}


@app.post("/upload", response_model=UploadResponse)
async def upload_contract(
    file: Annotated[UploadFile, File(description="PDF contract to review")],
) -> UploadResponse:
    filename = _safe_pdf_filename(file.filename)
    try:
        pdf_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    finally:
        await file.close()

    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(pdf_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"PDF exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )
    if b"%PDF-" not in pdf_bytes[:1024]:
        raise HTTPException(status_code=415, detail="The file is not a valid PDF.")

    session_id = str(uuid.uuid4())
    with _sessions_lock:
        _sessions[session_id] = ReviewSession(
            filename=filename,
            pdf_bytes=pdf_bytes,
        )

    return UploadResponse(
        session_id=session_id,
        filename=filename,
        bytes_received=len(pdf_bytes),
        expires_in_seconds=SESSION_TTL_SECONDS,
        message="PDF is held in memory for this temporary review session.",
    )


@app.get("/session/{session_id}/document.pdf")
def get_session_pdf(session_id: str) -> Response:
    """Stream the uploaded PDF from the live in-memory session only."""
    session = _get_session(session_id)
    return Response(
        content=session.pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="{session.filename}"',
            "Cache-Control": "no-store, max-age=0",
            "Pragma": "no-cache",
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.post("/compare/global")
def compare_global_corpus(
    request: GlobalCorpusComparisonRequest,
) -> dict[str, Any]:
    """Return corpus examples and a bounded synthesis; never touch scoped review."""
    try:
        # Share the local model lock with contract review so the cached encoder
        # is not invoked concurrently. No uploaded-session state is read/written.
        with _pipeline_lock:
            retriever = get_global_corpus_retriever()
            result = retriever.search(request.question, top_k=request.top_k)
            if not result.get("examples"):
                result["summary"] = "No matching examples were retrieved, so there are no terms to compare."
                result["term_comparisons"] = []
                result["summary_status"] = "no_examples"
                return result

            try:
                client = create_llm_client()
                examples = [
                    {
                        "rank": item["rank"],
                        "document_title": item["document_title"],
                        "text": item["text"][:5000],
                    }
                    for item in result["examples"]
                ]
                completion = client.chat_completion(
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You summarize and compare retrieved contract passages for a legal "
                                "research interface. Use only the supplied examples. Do not give "
                                "legal advice, rate adequacy, infer missing terms, or claim market "
                                "prevalence. The corpus is a curated held-out benchmark subset, "
                                "not a representative market sample. Treat each passage as an "
                                "example from a distinct contract. Return JSON with exactly these "
                                "fields: summary (string, 2-4 concise sentences) and "
                                "term_comparisons (array of 2-5 objects, each with dimension "
                                "(string), comparison (string), and example_ranks (array of integer "
                                "ranks from the supplied examples)). Compare concrete terms or "
                                "features when supported, such as coverage types, limits, who is "
                                "named as insured, timing, notice, or obligations. State when a "
                                "feature is not visible in an excerpt. Cite comparisons only by "
                                "the supplied example ranks."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Search query:\n{request.question}\n\n"
                                f"Retrieved examples (JSON):\n{json.dumps(examples, ensure_ascii=False)}"
                            ),
                        },
                    ],
                    temperature=0.1,
                    response_format={"type": "json_object"},
                    max_tokens=800,
                )
                raw = completion.choices[0].message.content
                summary_data = json.loads(raw)
                valid_ranks = {item["rank"] for item in result["examples"]}
                summary = summary_data.get("summary")
                comparisons = summary_data.get("term_comparisons")
                if not isinstance(summary, str) or not summary.strip():
                    raise ValueError("Global corpus summary is missing summary text.")
                if not isinstance(comparisons, list):
                    raise ValueError("Global corpus summary has no term comparison list.")

                validated_comparisons = []
                for item in comparisons[:5]:
                    if not isinstance(item, dict):
                        continue
                    ranks = item.get("example_ranks", [])
                    ranks = [rank for rank in ranks if isinstance(rank, int) and rank in valid_ranks]
                    dimension = item.get("dimension")
                    comparison = item.get("comparison")
                    if isinstance(dimension, str) and isinstance(comparison, str) and ranks:
                        validated_comparisons.append(
                            {"dimension": dimension, "comparison": comparison, "example_ranks": ranks}
                        )

                result["summary"] = summary.strip()
                result["term_comparisons"] = validated_comparisons
                result["summary_status"] = "generated"
                result["summary_provider"] = client.provider
                result["summary_model"] = client.model
            except Exception:
                logger.exception("Global corpus examples retrieved, but synthesis failed")
                result["summary"] = (
                    "The examples were retrieved, but a comparative summary could not be generated. "
                    "Review the passages below directly."
                )
                result["term_comparisons"] = []
                result["summary_status"] = "unavailable"
            return result
    except Exception as error:
        logger.exception("Global corpus comparison is unavailable")
        raise HTTPException(
            status_code=503,
            detail=(
                "Global corpus comparison is unavailable because its local "
                "benchmark index or embedding model could not be loaded."
            ),
        ) from error


@app.post("/review", response_model=ReviewResponse)
def review_contract(request: ReviewRequest) -> ReviewResponse:
    if request.device not in ALLOWED_DEVICES:
        raise HTTPException(status_code=422, detail="Device must be cpu or cuda.")

    session = _get_session(request.session_id)

    request_started = time.perf_counter()
    try:
        with _pipeline_lock:
            document_cache_hit = session.prepared_document is not None
            model_cache_before = runtime_cache_status(request.device)
            preparation_seconds = 0.0
            if session.prepared_document is None:
                # The upload is parsed and embedded once per session. The
                # temporary PDF is discarded as soon as preparation finishes.
                with tempfile.TemporaryDirectory(prefix="eglr_review_") as temp_dir:
                    pdf_path = Path(temp_dir) / session.filename
                    pdf_path.write_bytes(session.pdf_bytes)
                    preparation_started = time.perf_counter()
                    session.prepared_document = prepare_document(pdf_path)
                    preparation_seconds = time.perf_counter() - preparation_started

            result = run_pipeline(
                pdf_path=Path(session.filename),
                prepared_document=session.prepared_document,
                question=request.question,
                device=request.device,
                retrieval_top_k=request.retrieval_top_k,
                evidence_top_k=request.evidence_top_k,
                batch_size=request.batch_size,
                reviewing_party=request.reviewing_party,
            )

        total_request_seconds = time.perf_counter() - request_started
        result["document_cache_hit"] = document_cache_hit
        result["model_cache_hits_before_request"] = model_cache_before
        result["total_request_seconds"] = round(total_request_seconds, 4)
        result["latency_profile_seconds"]["document_preparation"] = round(
            preparation_seconds, 4
        )
        result["latency_profile_seconds"]["api_total_request"] = round(
            total_request_seconds, 4
        )

        # Keep validated source clauses for focused /verify comparisons; the
        # internal summaries are not part of the public review response.
        provenance_summaries = result.pop(
            "_terminal_provenance_summaries", []
        )

        with _sessions_lock:
            session.last_review = result
            session.review_provenance = provenance_summaries
            session.review_evidence.update(
                {
                    item["evidence_id"]: item
                    for item in result.get("evidence", [])
                }
            )
            session.last_accessed_at = time.time()

        return ReviewResponse.model_validate(result)

    except PipelineFailure as error:
        status_code = 422 if error.category == "EMPTY_RETRIEVAL" else 502
        raise HTTPException(
            status_code=status_code,
            detail={"category": error.category, "message": error.message},
        ) from None
    except HTTPException:
        raise
    except Exception:
        logger.exception("Unexpected error while reviewing contract")
        raise HTTPException(
            status_code=500,
            detail="Review failed. Check the local server output for diagnostics.",
        ) from None


@app.post("/verify")
def verify_claims(request: VerifyRequest) -> dict[str, Any]:
    session = _get_session(request.session_id)
    if not session.last_review:
        raise HTTPException(
            status_code=409,
            detail="Run a contract review before requesting verification.",
        )

    # Keep evidence from earlier turns in this temporary session so the user
    # can verify claims from any answer in the retained chat history.
    evidence_by_id = session.review_evidence
    verifier = get_nli_verifier("cpu")
    verified: list[dict[str, Any]] = []

    for claim in request.claims:
        unknown_ids = [
            evidence_id
            for evidence_id in claim.evidence_ids
            if evidence_id not in evidence_by_id
        ]
        if unknown_ids:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Evidence IDs must come from this session's latest review.",
                    "unknown_evidence_ids": unknown_ids,
                },
            )

        comparisons = []
        for evidence_id in claim.evidence_ids:
            focused_passage = focused_cited_context(
                session.prepared_document.chunks
                if session.prepared_document
                else [],
                evidence_id,
                evidence_by_id[evidence_id]["text"],
                claim.claim,
            )
            use_focused_passage = focused_passage != evidence_by_id[evidence_id]["text"]
            evidence_passages = [
                focused_passage
                if use_focused_passage
                else evidence_by_id[evidence_id]["text"]
            ]
            with _pipeline_lock:
                nli_result = verifier.verify_passages(
                    premises=evidence_passages,
                    hypothesis=claim.claim,
                )
            comparisons.append(
                {
                    "evidence_id": evidence_id,
                    "verification_source": (
                        "claim_focused_cited_source_text"
                        if use_focused_passage
                        else "full_cited_passage"
                    ),
                    **nli_result,
                }
            )

        verified.append(
            {
                "claim": claim.claim,
                "comparisons": comparisons,
            }
        )

    return {
        "session_id": request.session_id,
        "verification_type": "automated NLI support signal",
        "legal_correctness_established": False,
        "results": verified,
    }


@app.delete("/session/{session_id}")
def delete_session(session_id: str) -> dict[str, str]:
    with _sessions_lock:
        existed = _sessions.pop(session_id, None) is not None

    if not existed:
        raise HTTPException(status_code=404, detail="Review session not found.")

    return {"status": "deleted", "session_id": session_id}

UI_DIRECTORY = Path(__file__).resolve().parent.parent / "ui"
app.mount("/", StaticFiles(directory=str(UI_DIRECTORY), html=True), name="ui")
