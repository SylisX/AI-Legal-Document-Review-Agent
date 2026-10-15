"""Phase 11 Task 4 — benchmark orchestration for verifier comparison."""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
from typing import Any, Callable

from src.generation.llm_client import create_llm_client
from src.generation.prompts import EVIDENCE_CONSTRAINED_SYSTEM_PROMPT
from src.generation.schemas import LegalReview


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

BENCHMARK_SPLITS_PATH = OUTPUTS_DIR / "benchmark_splits.json"
BM25_CORPUS_PATH = OUTPUTS_DIR / "bm25_benchmark_corpus.json"
FROZEN_POOL_PATH = OUTPUTS_DIR / "frozen_hybrid_candidate_pool.json"
RERANKED_PATH = OUTPUTS_DIR / "phase7_task2_reranked_per_query.json"
SCOPED_RETRIEVAL_PATH = (
    OUTPUTS_DIR
    / "phase11_task4_scope_experiment"
    / "per_query_results.json"
)
SCOPED_RERANKED_PILOT_PATH = (
    OUTPUTS_DIR
    / "phase11_task4_scope_experiment"
    / "scoped_reranked_pilot.json"
)
SCOPED_RERANKED_FULL_PATH = (
    OUTPUTS_DIR
    / "phase11_task4_scope_experiment"
    / "scoped_reranked_full.json"
)

CONDITIONS = (
    "zero_shot",
    "vanilla_rag",
    "eglr_hv",
)

EXPECTED_FULL_QUESTIONS = 924

# Local safety cap retained for the original Groq benchmark configuration.
# Gemini has project-level RPM, input TPM, and RPD quotas; this cumulative
# daily token cap is not a Gemini quota and must not gate Gemini runs.
DAILY_TOKEN_BUDGET = 170_000

# Budget tracking is persisted in the benchmark checkpoint.
TOKEN_BUDGET_DATE_KEY = "token_budget_date"
DAILY_PROMPT_TOKENS_KEY = "daily_prompt_tokens"
DAILY_COMPLETION_TOKENS_KEY = "daily_completion_tokens"
DAILY_TOTAL_TOKENS_KEY = "daily_total_tokens"

# Conservative local guard for the Gemini free-tier limits shown in AI Studio.
# The 300-attempt cap leaves headroom below the displayed 500 requests/day.
GEMINI_DAILY_REQUEST_BUDGET = 400
GEMINI_MIN_REQUEST_INTERVAL_SECONDS = 6.0

REQUEST_BUDGET_DATE_KEY = "gemini_request_budget_date"
DAILY_REQUEST_ATTEMPTS_KEY = "gemini_daily_request_attempts"
LAST_REQUEST_AT_KEY = "gemini_last_request_at_utc"


class GeminiDailyRequestBudgetReached(RuntimeError):
    """Raised when the local Gemini daily request safety cap is reached."""

@dataclass(frozen=True)
class BenchmarkQuestion:
    """One benchmark question and its gold document context."""

    question_id: str
    document_id: str
    question_text: str


@dataclass(frozen=True)
class BenchmarkArtifacts:
    """Loaded artifacts required for Phase 11 Task 4."""

    questions: list[BenchmarkQuestion]
    bm25_corpus: dict[str, Any]
    bm25_results: list[dict[str, Any]]
    frozen_pool: dict[str, Any]
    reranked_output: list[dict[str, Any]]
    scoped_retrieval_results: list[dict[str, Any]]
    corpus_chunks_by_id: dict[str, dict[str, Any]]


def _load_json(path: Path) -> Any:
    """Load one JSON artifact from the project outputs directory."""

    if not path.exists():
        raise FileNotFoundError(
            f"Required benchmark artifact not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _save_json(path: Path, data: dict[str, Any]) -> None:
    """Write one benchmark artifact atomically enough for checkpoint use."""

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )

    temporary_path.replace(path)


def _current_utc_date() -> str:
    """Return the current UTC calendar date."""

    return datetime.now(timezone.utc).date().isoformat()


def _initialize_daily_token_budget(
    checkpoint: dict[str, Any],
) -> None:
    """
    Initialize or reset the local daily token budget.

    A new UTC calendar day starts with a fresh local budget. The
    benchmark checkpoint itself is preserved; only the daily
    accounting counters are reset.
    """

    current_date = _current_utc_date()
    stored_date = checkpoint.get(TOKEN_BUDGET_DATE_KEY)

    if stored_date != current_date:
        checkpoint[TOKEN_BUDGET_DATE_KEY] = current_date
        checkpoint[DAILY_PROMPT_TOKENS_KEY] = 0
        checkpoint[DAILY_COMPLETION_TOKENS_KEY] = 0
        checkpoint[DAILY_TOTAL_TOKENS_KEY] = 0

    else:
        checkpoint.setdefault(DAILY_PROMPT_TOKENS_KEY, 0)
        checkpoint.setdefault(DAILY_COMPLETION_TOKENS_KEY, 0)
        checkpoint.setdefault(DAILY_TOTAL_TOKENS_KEY, 0)


def _get_daily_token_usage(
    checkpoint: dict[str, Any],
) -> int:
    """Return the locally recorded token usage for the current day."""

    _initialize_daily_token_budget(checkpoint)

    value = checkpoint.get(DAILY_TOTAL_TOKENS_KEY, 0)

    if not isinstance(value, int):
        return 0

    return value

def _current_pacific_date() -> str:
    """Return the current Pacific date used by Gemini's daily quota."""
    return datetime.now(
        ZoneInfo("America/Los_Angeles")
    ).date().isoformat()


def _initialize_gemini_request_budget(
    checkpoint: dict[str, Any],
) -> None:
    """Initialize or reset the local Gemini request counter by Pacific date."""
    current_date = _current_pacific_date()

    if checkpoint.get(REQUEST_BUDGET_DATE_KEY) != current_date:
        checkpoint[REQUEST_BUDGET_DATE_KEY] = current_date
        checkpoint[DAILY_REQUEST_ATTEMPTS_KEY] = 0
        checkpoint[LAST_REQUEST_AT_KEY] = None
    else:
        checkpoint.setdefault(DAILY_REQUEST_ATTEMPTS_KEY, 0)
        checkpoint.setdefault(LAST_REQUEST_AT_KEY, None)


def _before_gemini_api_attempt(
    checkpoint: dict[str, Any],
    output_path: Path,
) -> None:
    """Pace and persist one Gemini API attempt before sending it."""
    _initialize_gemini_request_budget(checkpoint)

    attempts = checkpoint.get(DAILY_REQUEST_ATTEMPTS_KEY, 0)
    if not isinstance(attempts, int):
        attempts = 0

    if attempts >= GEMINI_DAILY_REQUEST_BUDGET:
        raise GeminiDailyRequestBudgetReached(
            "Local Gemini daily request budget reached "
            f"({attempts}/{GEMINI_DAILY_REQUEST_BUDGET}). "
            "The checkpoint is saved; resume after the Pacific daily quota resets."
        )

    previous_request = checkpoint.get(LAST_REQUEST_AT_KEY)
    if isinstance(previous_request, str):
        try:
            previous_time = datetime.fromisoformat(previous_request)
            if previous_time.tzinfo is None:
                previous_time = previous_time.replace(tzinfo=timezone.utc)

            elapsed = (
                datetime.now(timezone.utc)
                - previous_time.astimezone(timezone.utc)
            ).total_seconds()

            remaining = GEMINI_MIN_REQUEST_INTERVAL_SECONDS - elapsed
            if remaining > 0:
                time.sleep(remaining)
        except ValueError:
            # An invalid saved timestamp should not prevent the run.
            pass

    # The date may have changed while waiting.
    _initialize_gemini_request_budget(checkpoint)

    attempts = checkpoint.get(DAILY_REQUEST_ATTEMPTS_KEY, 0)
    if not isinstance(attempts, int):
        attempts = 0

    if attempts >= GEMINI_DAILY_REQUEST_BUDGET:
        raise GeminiDailyRequestBudgetReached(
            "Local Gemini daily request budget reached "
            f"({attempts}/{GEMINI_DAILY_REQUEST_BUDGET}). "
            "The checkpoint is saved; resume after the Pacific daily quota resets."
        )

    checkpoint[DAILY_REQUEST_ATTEMPTS_KEY] = attempts + 1
    checkpoint[LAST_REQUEST_AT_KEY] = datetime.now(
        timezone.utc
    ).isoformat()
    checkpoint["gemini_daily_request_budget"] = (
        GEMINI_DAILY_REQUEST_BUDGET
    )

    # Save before the network call so interrupted/retried calls are counted.
    _save_json(output_path, checkpoint)

def _record_token_usage(
    checkpoint: dict[str, Any],
    result: dict[str, Any],
) -> int:
    """
    Record token usage from one successful LLM response.

    Returns the number of tokens added to the daily budget.
    """

    _initialize_daily_token_budget(checkpoint)

    prompt_tokens = result.get("prompt_tokens")
    completion_tokens = result.get("completion_tokens")

    if not isinstance(prompt_tokens, int):
        prompt_tokens = 0

    if not isinstance(completion_tokens, int):
        completion_tokens = 0

    total_tokens = prompt_tokens + completion_tokens

    checkpoint[DAILY_PROMPT_TOKENS_KEY] = (
        checkpoint.get(DAILY_PROMPT_TOKENS_KEY, 0)
        + prompt_tokens
    )

    checkpoint[DAILY_COMPLETION_TOKENS_KEY] = (
        checkpoint.get(DAILY_COMPLETION_TOKENS_KEY, 0)
        + completion_tokens
    )

    checkpoint[DAILY_TOTAL_TOKENS_KEY] = (
        checkpoint.get(DAILY_TOTAL_TOKENS_KEY, 0)
        + total_tokens
    )

    return total_tokens


def load_benchmark_questions(
    schema_path: Path = OUTPUTS_DIR / "benchmark_schema.json",
    splits_path: Path = BENCHMARK_SPLITS_PATH,
) -> list[BenchmarkQuestion]:
    """Load valid questions belonging to the held-out test documents."""

    schema = _load_json(schema_path)
    splits = _load_json(splits_path)

    document_assignments = splits.get("document_assignments")

    if not isinstance(document_assignments, list):
        raise ValueError(
            "benchmark_splits.json does not contain a valid "
            "document_assignments list."
        )

    test_documents = {
        record.get("document_id")
        for record in document_assignments
        if isinstance(record, dict)
        and record.get("split") == "test"
        and isinstance(record.get("document_id"), str)
    }

    if not test_documents:
        raise ValueError(
            "No test documents found in benchmark_splits.json."
        )

    questions: list[BenchmarkQuestion] = []

    for record in schema.get("questions", []):
        if not isinstance(record, dict):
            continue

        question_id = record.get("question_id")
        document_id = record.get("document_id")
        question_text = record.get("question_text")

        if document_id not in test_documents:
            continue

        if not all(
            isinstance(value, str) and value.strip()
            for value in (
                question_id,
                document_id,
                question_text,
            )
        ):
            continue

        questions.append(
            BenchmarkQuestion(
                question_id=question_id,
                document_id=document_id,
                question_text=question_text,
            )
        )

    if not questions:
        raise ValueError("No valid test questions were loaded.")

    return questions


def select_pilot_questions(
    questions: list[BenchmarkQuestion],
    reranked_output: list[dict[str, Any]],
    pilot_size: int = 20,
) -> list[BenchmarkQuestion]:
    """Select a deterministic pilot from questions with reranking artifacts."""

    if pilot_size <= 0:
        raise ValueError("pilot_size must be greater than zero.")

    reranked_question_ids = [
        record.get("question_id")
        for record in reranked_output
        if isinstance(record, dict)
        and isinstance(record.get("question_id"), str)
    ]

    if len(reranked_question_ids) != len(reranked_output):
        raise ValueError(
            "Reranked output contains invalid question records."
        )

    question_by_id = {
        question.question_id: question
        for question in questions
    }

    pilot: list[BenchmarkQuestion] = []

    for question_id in reranked_question_ids:
        question = question_by_id.get(question_id)

        if question is None:
            raise ValueError(
                "Reranked question is missing from the test benchmark: "
                f"{question_id}"
            )

        pilot.append(question)

        if len(pilot) == pilot_size:
            break

    if len(pilot) != pilot_size:
        raise ValueError(
            f"Could only select {len(pilot)} pilot questions from "
            f"{len(reranked_question_ids)} reranked questions."
        )

    return pilot


def select_questions_by_ids(
    questions: list[BenchmarkQuestion],
    question_ids: list[str],
) -> list[BenchmarkQuestion]:
    """Select questions by an explicit ID list, preserving its order."""

    if not question_ids:
        raise ValueError("The matched question ID list is empty.")
    if len(set(question_ids)) != len(question_ids):
        raise ValueError("The matched question ID list contains duplicates.")

    question_by_id = {question.question_id: question for question in questions}
    missing = [question_id for question_id in question_ids if question_id not in question_by_id]
    if missing:
        raise ValueError(
            "Matched question IDs are missing from benchmark_splits.json: "
            + ", ".join(missing[:3])
        )
    return [question_by_id[question_id] for question_id in question_ids]


def load_scoped_pilot_question_ids(expected_count: int) -> list[str]:
    """Read the completed scoped pilot IDs for a matched global run."""

    pilot = _load_json(SCOPED_RERANKED_PILOT_PATH)
    if not isinstance(pilot, dict) or pilot.get("status") != "completed":
        raise ValueError("Scoped reranked pilot must be completed first.")
    results = pilot.get("results")
    if not isinstance(results, list):
        raise ValueError("Scoped reranked pilot has no results list.")
    question_ids = [
        record.get("question_id")
        for record in results
        if isinstance(record, dict) and isinstance(record.get("question_id"), str)
    ]
    if len(question_ids) != len(results):
        raise ValueError("Scoped reranked pilot contains invalid question records.")
    if len(question_ids) != expected_count:
        raise ValueError(
            f"Scoped pilot has {len(question_ids)} questions; "
            f"--smoke-size requested {expected_count}."
        )
    return question_ids


def select_full_questions(
    questions: list[BenchmarkQuestion],
    reranked_output: list[dict[str, Any]],
) -> list[BenchmarkQuestion]:
    """
    Select the frozen 924-question evaluation universe in the deterministic
    order used by the reranking artifact.

    The complete CUAD test split contains more questions, but Phase 11 Task 4
    evaluates the common frozen/reranked subset established by Phase 7.
    """

    reranked_question_ids = [
        record.get("question_id")
        for record in reranked_output
        if isinstance(record, dict)
        and isinstance(record.get("question_id"), str)
    ]

    if len(reranked_question_ids) != len(reranked_output):
        raise ValueError(
            "Reranked output contains invalid question records."
        )

    question_by_id = {
        question.question_id: question
        for question in questions
    }

    selected: list[BenchmarkQuestion] = []
    seen_ids: set[str] = set()

    for question_id in reranked_question_ids:
        if question_id in seen_ids:
            raise ValueError(
                f"Duplicate question ID in reranked output: {question_id}"
            )

        question = question_by_id.get(question_id)

        if question is None:
            raise ValueError(
                "Reranked question is missing from the test benchmark: "
                f"{question_id}"
            )

        selected.append(question)
        seen_ids.add(question_id)

    if len(selected) != EXPECTED_FULL_QUESTIONS:
        raise ValueError(
            "Frozen/reranked evaluation set must contain exactly 924 questions. "
            f"Loaded {len(selected)} questions."
        )

    return selected


def load_benchmark_artifacts(
    retrieval_scope: str = "global",
    benchmark_mode: str = "smoke",
) -> BenchmarkArtifacts:
    """Load the benchmark artifacts needed for the selected retrieval scope."""

    questions = load_benchmark_questions()
    bm25_corpus = _load_json(BM25_CORPUS_PATH)
    chunks = bm25_corpus.get("chunks") if isinstance(bm25_corpus, dict) else None
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("BM25 corpus must contain a non-empty chunks list.")

    corpus_chunks_by_id: dict[str, dict[str, Any]] = {}
    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise ValueError("Every BM25 corpus chunk must be an object.")
        chunk_id = chunk.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("A BM25 corpus chunk is missing chunk_id.")
        if chunk_id in corpus_chunks_by_id:
            raise ValueError(f"Duplicate BM25 corpus chunk_id: {chunk_id}")
        corpus_chunks_by_id[chunk_id] = chunk

    scoped_retrieval_results: list[dict[str, Any]] = []

    if retrieval_scope == "scoped":
        scoped_data = _load_json(SCOPED_RETRIEVAL_PATH)
        if not isinstance(scoped_data, list):
            raise ValueError("Scoped retrieval artifact must be a list.")
        scoped_retrieval_results = scoped_data
        bm25_results: list[dict[str, Any]] = []
        frozen_pool: dict[str, Any] = {}
        scoped_reranked_path = (
            SCOPED_RERANKED_FULL_PATH
            if benchmark_mode == "full"
            else SCOPED_RERANKED_PILOT_PATH
        )
        scoped_reranked_artifact = _load_json(scoped_reranked_path)
        if not isinstance(scoped_reranked_artifact, dict):
            raise ValueError("Scoped reranking artifact must be an object.")
        if scoped_reranked_artifact.get("status") != "completed":
            raise ValueError(
                f"Scoped reranking artifact is not completed: {scoped_reranked_path}"
            )
        reranked_output = scoped_reranked_artifact.get("results")
        if not isinstance(reranked_output, list):
            raise ValueError(
                f"Scoped reranking artifact has no results list: {scoped_reranked_path}"
            )
    elif retrieval_scope == "global":
        bm25_data = _load_json(OUTPUTS_DIR / "bm25_baseline_per_query.json")
        if not isinstance(bm25_data, dict):
            raise ValueError("BM25 baseline artifact must be a dictionary.")
        bm25_results = bm25_data.get("results")
        if not isinstance(bm25_results, list):
            raise ValueError("BM25 baseline artifact has no results list.")
        frozen_pool = _load_json(FROZEN_POOL_PATH)
        reranked_output = _load_json(RERANKED_PATH)
    else:
        raise ValueError(f"Unsupported retrieval scope: {retrieval_scope}")

    if not isinstance(reranked_output, list):
        raise ValueError(
            "Reranked benchmark output must be a list."
        )

    return BenchmarkArtifacts(
        questions=questions,
        bm25_corpus=bm25_corpus,
        bm25_results=bm25_results,
        frozen_pool=frozen_pool,
        reranked_output=reranked_output,
        scoped_retrieval_results=scoped_retrieval_results,
        corpus_chunks_by_id=corpus_chunks_by_id,
    )


def build_condition_inputs(
    question: BenchmarkQuestion,
    bm25_results: list[dict[str, Any]],
    reranked_output: list[dict[str, Any]],
    retrieval_scope: str = "global",
    scoped_retrieval_results: list[dict[str, Any]] | None = None,
    corpus_chunks_by_id: dict[str, dict[str, Any]] | None = None,
    evidence_k: int = 5,
) -> dict[str, Any]:
    """Build the three controlled generation inputs for one question."""

    if evidence_k <= 0:
        raise ValueError(
            "evidence_k must be greater than zero."
        )

    reranked_record = next(
        (
            record
            for record in reranked_output
            if record.get("question_id") == question.question_id
        ),
        None,
    )

    if reranked_record is None:
        raise ValueError(
            "Reranked result not found for question: "
            f"{question.question_id}"
        )

    if retrieval_scope == "scoped":
        scoped_records = scoped_retrieval_results or []
        scoped_record = next(
            (
                record
                for record in scoped_records
                if record.get("question_id") == question.question_id
            ),
            None,
        )
        if scoped_record is None:
            raise ValueError(
                "Scoped retrieval result not found for question: "
                f"{question.question_id}"
            )
        if scoped_record.get("document_id") != question.document_id:
            raise ValueError(
                f"Scoped retrieval document mismatch for {question.question_id}."
            )

        methods = scoped_record.get("methods")
        scoped_bm25 = (
            methods.get("scoped_bm25") if isinstance(methods, dict) else None
        )
        top_50 = scoped_bm25.get("top_50") if isinstance(scoped_bm25, dict) else None
        if not isinstance(top_50, list) or not top_50:
            raise ValueError(
                f"No scoped BM25 evidence for {question.question_id}."
            )

        corpus_by_id = corpus_chunks_by_id or {}
        bm25_evidence = []
        for candidate in top_50[:evidence_k]:
            if candidate.get("document_id") != question.document_id:
                raise ValueError(
                    f"Scope violation in scoped BM25 for {question.question_id}."
                )
            chunk = corpus_by_id.get(candidate.get("chunk_id"))
            if chunk is None or chunk.get("document_id") != question.document_id:
                raise ValueError(
                    f"Scoped BM25 candidate is missing or cross-document for "
                    f"{question.question_id}."
                )
            bm25_evidence.append(
                {
                    **candidate,
                    "text": chunk.get("text"),
                    "document_title": chunk.get("document_title"),
                    "paragraph_index": chunk.get("paragraph_index"),
                }
            )

        eglr_evidence = reranked_record.get("top_5_evidence", [])[:evidence_k]
        if reranked_record.get("document_id") != question.document_id:
            raise ValueError(
                f"Scoped reranking document mismatch for {question.question_id}."
            )
        if any(
            item.get("document_id") != question.document_id
            for item in eglr_evidence
        ):
            raise ValueError(
                f"Scope violation in cross-encoder evidence for {question.question_id}."
            )
    else:
        bm25_record = next(
            (
                record
                for record in bm25_results
                if record.get("question_id") == question.question_id
            ),
            None,
        )
        if bm25_record is None:
            raise ValueError(
                "BM25 result not found for question: "
                f"{question.question_id}"
            )

        bm25_evidence = bm25_record.get("retrieved_results", [])[:evidence_k]
        eglr_evidence = reranked_record.get("top_5_evidence", [])[:evidence_k]

    if not bm25_evidence or (retrieval_scope == "global" and len(bm25_evidence) != evidence_k):
        raise ValueError(
            f"Expected BM25 evidence (up to {evidence_k} for scoped), got "
            f"{len(bm25_evidence)}."
        )

    if not eglr_evidence or (retrieval_scope == "global" and len(eglr_evidence) != evidence_k):
        raise ValueError(
            f"Expected EGLR-HV evidence (up to {evidence_k} for scoped), got "
            f"{len(eglr_evidence)}."
        )

    return {
        "zero_shot": {
            "question": question.question_text,
            "evidence": [],
        },
        "vanilla_rag": {
            "question": question.question_text,
            "evidence": build_evidence_payload(
                bm25_evidence
            ),
        },
        "eglr_hv": {
            "question": question.question_text,
            "evidence": build_evidence_payload(
                eglr_evidence
            ),
        },
    }


def build_evidence_payload(
    evidence_items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert retrieved chunks into the evidence format expected by the LLM."""

    payload: list[dict[str, Any]] = []

    for item in evidence_items:
        chunk_id = item.get("chunk_id")
        text = item.get("text")

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(
                "Evidence item is missing a valid chunk_id."
            )

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Evidence item {chunk_id} is missing valid text."
            )

        payload.append(
            {
                "evidence_id": chunk_id,
                "document_id": item.get("document_id"),
                "document_title": item.get("document_title"),
                "paragraph_index": item.get("paragraph_index"),
                "text": text,
            }
        )

    return payload


def format_evidence_for_prompt(
    evidence: list[dict[str, Any]],
) -> str:
    """Format retrieved evidence deterministically for the LLM."""

    if not evidence:
        return "No document evidence was supplied."

    sections: list[str] = []

    for item in evidence:
        sections.append(
            "\n".join(
                [
                    f"evidence_id: {item['evidence_id']}",
                    f"document_id: {item.get('document_id', '')}",
                    f"document_title: {item.get('document_title', '')}",
                    f"paragraph_index: {item.get('paragraph_index', '')}",
                    f"text: {item['text']}",
                ]
            )
        )

    return "\n\n--- EVIDENCE ITEM ---\n".join(sections)


def validate_structured_review(
    raw_content: str | None,
    evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate an LLM structured review against the supplied evidence."""

    if not isinstance(raw_content, str) or not raw_content.strip():
        return {
            "valid": False,
            "error_type": "empty_response",
            "error": "LLM returned no structured content.",
            "review": None,
            "cited_evidence_ids": [],
            "invalid_evidence_ids": [],
        }

    try:
        parsed = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        return {
            "valid": False,
            "error_type": "invalid_json",
            "error": str(exc),
            "review": None,
            "cited_evidence_ids": [],
            "invalid_evidence_ids": [],
        }

    try:
        review = LegalReview.model_validate(parsed)
    except Exception as exc:
        return {
            "valid": False,
            "error_type": "schema_validation_error",
            "error": str(exc),
            "review": None,
            "cited_evidence_ids": [],
            "invalid_evidence_ids": [],
        }

    supplied_evidence_ids = {
        item["evidence_id"]
        for item in evidence
        if isinstance(item.get("evidence_id"), str)
        and item["evidence_id"].strip()
    }

    claim_evidence_ids = {
        evidence_id
        for claim in review.atomic_claims
        for evidence_id in claim.cited_evidence_ids
    }

    summary_evidence_ids = set(
        review.cited_evidence_ids
    )

    all_cited_evidence_ids = (
        claim_evidence_ids | summary_evidence_ids
    )

    invalid_evidence_ids = sorted(
        all_cited_evidence_ids - supplied_evidence_ids
    )

    if invalid_evidence_ids:
        return {
            "valid": False,
            "error_type": "invalid_evidence_id",
            "error": (
                "The structured review cites evidence IDs that were not "
                "supplied to the condition."
            ),
            "review": review.model_dump(),
            "cited_evidence_ids": sorted(
                all_cited_evidence_ids
            ),
            "invalid_evidence_ids": invalid_evidence_ids,
        }

    return {
        "valid": True,
        "error_type": None,
        "error": None,
        "review": review.model_dump(),
        "cited_evidence_ids": sorted(
            all_cited_evidence_ids
        ),
        "invalid_evidence_ids": [],
    }


def run_single_condition(
    client: Any,
    condition_name: str,
    question: str,
    evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run one benchmark condition and return the raw LLM response."""

    if condition_name == "zero_shot":
        system_prompt = (
            "You are a legal document review assistant. "
            "Answer the user's question using only the question itself. "
            "Do not invent document evidence or evidence IDs. "
            "Clearly state when the requested information cannot be "
            "established from the information provided."
        )

        user_prompt = (
            f"Question:\n{question}\n\n"
            "No document evidence has been supplied. "
            "Provide your best answer without inventing evidence."
        )

    elif condition_name in {
        "vanilla_rag",
        "eglr_hv",
    }:
        system_prompt = EVIDENCE_CONSTRAINED_SYSTEM_PROMPT

        user_prompt = (
            f"Question:\n{question}\n\n"
            "SUPPLIED DOCUMENT EVIDENCE\n"
            "==========================\n"
            f"{format_evidence_for_prompt(evidence)}\n\n"
            "Return ONLY a valid JSON object using exactly this structure:\n"
            "{\n"
            '  "review_summary": "string",\n'
            '  "atomic_claims": [\n'
            "    {\n"
            '      "claim": "string",\n'
            '      "cited_evidence_ids": ["evidence_id"]\n'
            "    }\n"
            "  ],\n"
            '  "cited_evidence_ids": ["evidence_id"]\n'
            "}\n\n"
            "Schema requirements:\n"
            "- review_summary must be a non-empty string.\n"
            "- atomic_claims must be a JSON array.\n"
            "- Every atomic claim must contain a non-empty claim string.\n"
            "- Every atomic claim must contain at least one "
            "cited_evidence_ids value.\n"
            "- cited_evidence_ids must contain only evidence IDs "
            "supplied above.\n"
            "- The top-level cited_evidence_ids field must also be "
            "a JSON array.\n"
            "- Do not use fields such as highlights, explanation, "
            "document_name, relevant_sections, comment, or other "
            "fields not defined above.\n"
            "- Do not return Markdown, tables, code fences, or "
            "explanatory text outside the JSON object."
        )

    else:
        raise ValueError(
            f"Unknown benchmark condition: {condition_name}"
        )

    response_kwargs = {
        "messages": [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
        "temperature": 0.0,
    }

    if condition_name in {
        "vanilla_rag",
        "eglr_hv",
    }:
        response_kwargs["response_format"] = {
            "type": "json_object"
        }

    start_time = time.perf_counter()

    response = client.chat_completion(
        **response_kwargs
    )

    latency_seconds = (
        time.perf_counter() - start_time
    )

    choice = response.choices[0]
    message = choice.message

    usage = getattr(response, "usage", None)

    raw_content = getattr(
        message,
        "content",
        None,
    )

    structured_validation = None

    if condition_name in {
        "vanilla_rag",
        "eglr_hv",
    }:
        structured_validation = validate_structured_review(
            raw_content=raw_content,
            evidence=evidence,
        )

    return {
        "condition": condition_name,
        "raw_content": raw_content,
        "structured_validation": structured_validation,
        "finish_reason": getattr(
            choice,
            "finish_reason",
            None,
        ),
        "prompt_tokens": (
            getattr(
                usage,
                "prompt_tokens",
                None,
            )
            if usage is not None
            else None
        ),
        "completion_tokens": (
            getattr(
                usage,
                "completion_tokens",
                None,
            )
            if usage is not None
            else None
        ),
        "latency_seconds": round(
            latency_seconds,
            4,
        ),
    }


def _get_status_code(exception: Exception) -> int | None:
    """Extract an HTTP status code from an SDK exception if available."""

    for attribute_name in (
        "status_code",
        "status",
    ):
        value = getattr(
            exception,
            attribute_name,
            None,
        )

        if isinstance(value, int):
            return value

    response = getattr(
        exception,
        "response",
        None,
    )

    if response is not None:
        value = getattr(
            response,
            "status_code",
            None,
        )

        if isinstance(value, int):
            return value

    return None


def _is_daily_quota_error(
    exception: Exception,
) -> bool:
    """
    Detect provider errors indicating a daily token/request quota.

    These errors should not be retried repeatedly because waiting a few
    seconds does not reset a daily provider quota.
    """

    message = str(exception).lower()

    daily_quota_markers = (
        "tokens per day",
        "token per day",
        "tpd",
        "daily token",
        "daily limit",
        "daily quota",
    )

    return any(
        marker in message
        for marker in daily_quota_markers
    )


def _is_transient_api_error(
    exception: Exception,
) -> bool:
    """
    Identify errors that are reasonable to retry.

    Retry:
    - rate limits / HTTP 429
    - HTTP 500–599
    - SDK exceptions explicitly named as rate-limit/server errors

    Do not retry ordinary validation, authentication, configuration,
    malformed-request, daily-quota, or other permanent failures.
    """

    if _is_daily_quota_error(exception):
        return False

    status_code = _get_status_code(exception)

    if status_code == 429:
        return True

    if status_code is not None and 500 <= status_code <= 599:
        return True

    class_name = type(exception).__name__.lower()

    transient_names = (
        "ratelimiterror",
        "internalservererror",
        "serviceunavailableerror",
        "apiconnectionerror",
        "timeout",
    )

    return any(
        name in class_name
        for name in transient_names
    )


def run_with_retry(
    client: Any,
    condition_name: str,
    question: str,
    evidence: list[dict[str, Any]],
    max_retries: int = 5,
    base_delay_seconds: float = 2.0,
    max_delay_seconds: float = 30.0,
    before_request: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Run one condition with bounded exponential retry for transient errors."""

    if max_retries < 0:
        raise ValueError(
            "max_retries must be zero or greater."
        )

    attempt = 0

    while True:
        try:
            if before_request is not None:
                before_request()
            result = run_single_condition(
                client=client,
                condition_name=condition_name,
                question=question,
                evidence=evidence,
            )

            result["attempts"] = attempt + 1

            return result

        except Exception as exc:
            if (
                not _is_transient_api_error(exc)
                or attempt >= max_retries
            ):
                raise

            delay = min(
                base_delay_seconds * (2 ** attempt),
                max_delay_seconds,
            )

            jitter = random.uniform(
                0.0,
                min(1.0, delay * 0.25),
            )

            total_delay = delay + jitter

            print(
                f"    Transient API error "
                f"({type(exc).__name__}). "
                f"Retrying in {total_delay:.2f}s "
                f"(retry {attempt + 1}/{max_retries})..."
            )

            time.sleep(total_delay)
            attempt += 1


def _new_output_skeleton(
    mode: str,
    retrieval_scope: str,
    questions: list[BenchmarkQuestion],
    client: Any,
) -> dict[str, Any]:
    """Create a new checkpoint artifact."""

    current_date = _current_utc_date()

    return {
        "schema_version": "phase11-task4-benchmark-v1",
        "phase": 11,
        "task": 4,
        "task_name": (
            "Benchmark Zero-shot LLM vs Vanilla RAG vs EGLR-HV"
        ),
        "mode": mode,
        "retrieval_scope": retrieval_scope,
        "status": "in_progress",
        "provider": client.provider,
        "model": client.model,
        "temperature": 0.0,
        "question_count": len(questions),
        "benchmark_question_ids": [
            question.question_id for question in questions
        ],
        "conditions": list(CONDITIONS),
        "expected_llm_calls": (
            len(questions) * len(CONDITIONS)
        ),
        "completed_questions": 0,
        "successful_calls": 0,
        "failed_calls": 0,
        "vanilla_rag_valid_structured_outputs": 0,
        "eglr_hv_valid_structured_outputs": 0,
        "token_budget_date": current_date,
        "daily_prompt_tokens": 0,
        "daily_completion_tokens": 0,
        "daily_total_tokens": 0,
        "daily_token_budget": DAILY_TOKEN_BUDGET,
        "results": [],
    }


def _load_or_create_checkpoint(
    output_path: Path,
    mode: str,
    retrieval_scope: str,
    questions: list[BenchmarkQuestion],
    client: Any,
) -> dict[str, Any]:
    """Load an existing compatible checkpoint or create a new one."""

    if not output_path.exists():
        return _new_output_skeleton(
            mode=mode,
            retrieval_scope=retrieval_scope,
            questions=questions,
            client=client,
        )

    existing = _load_json(output_path)

    if not isinstance(existing, dict):
        raise ValueError(
            f"Existing checkpoint is not a JSON object: {output_path}"
        )

    if existing.get("schema_version") != (
        "phase11-task4-benchmark-v1"
    ):
        raise ValueError(
            "Existing checkpoint has an incompatible schema version."
        )

    if existing.get("mode") != mode:
        raise ValueError(
            "Existing checkpoint mode does not match the requested mode."
        )

    if existing.get("retrieval_scope", "global") != retrieval_scope:
        raise ValueError(
            "Existing checkpoint retrieval scope does not match the requested "
            "scope. Use a separate output file for each retrieval scope."
        )

    if existing.get("provider") != client.provider:
        raise ValueError(
            "Existing checkpoint provider does not match the active provider. "
            "Use a separate output file for each provider."
        )

    if existing.get("model") != client.model:
        raise ValueError(
            "Existing checkpoint model does not match the active model. "
            "Use a separate output file for each model."
        )

    existing_results = existing.get("results")

    if not isinstance(existing_results, list):
        raise ValueError(
            "Existing checkpoint does not contain a valid results list."
        )

    expected_ids = [
        question.question_id
        for question in questions
    ]

    stored_expected_ids = existing.get("benchmark_question_ids")
    if (
        isinstance(stored_expected_ids, list)
        and stored_expected_ids != expected_ids
    ):
        raise ValueError(
            "Existing checkpoint question set/order does not match the "
            "requested benchmark. Use a separate output file."
        )

    existing_ids = [
        record.get("question_id")
        for record in existing_results
        if isinstance(record, dict)
    ]

    if len(existing_ids) != len(set(existing_ids)):
        raise ValueError(
            "Existing checkpoint contains duplicate question IDs."
        )

    if any(
        question_id not in expected_ids
        for question_id in existing_ids
    ):
        raise ValueError(
            "Existing checkpoint contains questions outside "
            "the requested benchmark."
        )

    return existing


def _recalculate_checkpoint_summary(
    checkpoint: dict[str, Any],
) -> None:
    """Recalculate counters from condition-level results."""

    results = checkpoint.get("results", [])

    successful_calls = 0
    failed_calls = 0
    vanilla_valid = 0
    eglr_valid = 0

    for question_result in results:
        conditions = question_result.get(
            "conditions",
            {},
        )

        for condition_name in CONDITIONS:
            condition_result = conditions.get(
                condition_name
            )

            if not isinstance(condition_result, dict):
                continue

            if condition_result.get("status") == "success":
                successful_calls += 1

                if condition_name == "vanilla_rag":
                    validation = condition_result.get(
                        "structured_validation"
                    )

                    if (
                        isinstance(validation, dict)
                        and validation.get("valid") is True
                    ):
                        vanilla_valid += 1

                if condition_name == "eglr_hv":
                    validation = condition_result.get(
                        "structured_validation"
                    )

                    if (
                        isinstance(validation, dict)
                        and validation.get("valid") is True
                    ):
                        eglr_valid += 1

            elif condition_result.get("status") == "error":
                failed_calls += 1

    checkpoint["completed_questions"] = len(
        results
    )

    checkpoint["successful_calls"] = successful_calls
    checkpoint["failed_calls"] = failed_calls

    checkpoint[
        "vanilla_rag_valid_structured_outputs"
    ] = vanilla_valid

    checkpoint[
        "eglr_hv_valid_structured_outputs"
    ] = eglr_valid


def _get_existing_question_result(
    checkpoint: dict[str, Any],
    question_id: str,
) -> dict[str, Any] | None:
    """Find a previously checkpointed question result."""

    for result in checkpoint.get("results", []):
        if (
            isinstance(result, dict)
            and result.get("question_id") == question_id
        ):
            return result

    return None


def _upsert_question_result(
    checkpoint: dict[str, Any],
    question_result: dict[str, Any],
) -> None:
    """Insert or replace one question result."""

    question_id = question_result["question_id"]

    results = checkpoint.setdefault(
        "results",
        [],
    )

    for index, existing in enumerate(results):
        if (
            isinstance(existing, dict)
            and existing.get("question_id") == question_id
        ):
            results[index] = question_result
            return

    results.append(question_result)


def _all_conditions_successful(
    question_result: dict[str, Any] | None,
) -> bool:
    """Return True only if all three conditions completed successfully."""

    if not isinstance(question_result, dict):
        return False

    conditions = question_result.get(
        "conditions",
        {},
    )

    return all(
        isinstance(
            conditions.get(condition_name),
            dict,
        )
        and conditions[condition_name].get("status")
        == "success"
        for condition_name in CONDITIONS
    )


def _mark_token_budget_pause(
    checkpoint: dict[str, Any],
    output_path: Path,
) -> None:
    """Persist a clean token-budget pause."""

    checkpoint["status"] = "paused_token_budget"
    checkpoint["pause_reason"] = (
        "Local daily token budget reached."
    )

    _recalculate_checkpoint_summary(checkpoint)
    _save_json(
        output_path,
        checkpoint,
    )


def run_benchmark(
    mode: str,
    retrieval_scope: str,
    questions: list[BenchmarkQuestion],
    artifacts: BenchmarkArtifacts,
    client: Any,
    output_path: Path,
    max_retries: int = 5,
) -> dict[str, Any]:
    """Run or resume a benchmark with condition-level checkpointing."""

    checkpoint = _load_or_create_checkpoint(
        output_path=output_path,
        mode=mode,
        retrieval_scope=retrieval_scope,
        questions=questions,
        client=client,
    )

    checkpoint["provider"] = client.provider
    checkpoint["model"] = client.model
    checkpoint["retrieval_scope"] = retrieval_scope
    checkpoint["temperature"] = 0.0
    token_budget_applies = client.provider == "groq"
    checkpoint["daily_token_budget"] = (
        DAILY_TOKEN_BUDGET if token_budget_applies else None
    )

    # Reset the local budget automatically when the UTC date changes.
    _initialize_daily_token_budget(checkpoint)

    before_request = None
    if client.provider == "gemini":
        _initialize_gemini_request_budget(checkpoint)
        before_request = lambda: _before_gemini_api_attempt(
            checkpoint,
            output_path,
        )

    _recalculate_checkpoint_summary(checkpoint)

    _save_json(
        output_path,
        checkpoint,
    )

    question_by_id = {
        question.question_id: question
        for question in questions
    }

    print("=" * 70)
    print(
        f"PHASE 11 TASK 4 — {mode.upper()} BENCHMARK"
    )
    print("=" * 70)
    print(f"Provider: {client.provider}")
    print(f"Model: {client.model}")
    print(f"Questions: {len(questions)}")
    print(f"Retrieval scope: {retrieval_scope}")
    print(
        "Conditions: "
        "zero_shot, vanilla_rag, eglr_hv"
    )
    print(
        "Expected LLM calls: "
        f"{len(questions) * len(CONDITIONS)}"
    )
    if token_budget_applies:
        print(f"Local daily token budget (Groq): {DAILY_TOKEN_BUDGET:,}")
    else:
        print("Local daily token budget: not applied to this provider")
    if client.provider == "gemini":
        print(
            "Gemini local request guard: "
            f"{GEMINI_DAILY_REQUEST_BUDGET} attempts/day; "
            f"minimum interval {GEMINI_MIN_REQUEST_INTERVAL_SECONDS:.1f}s"
        )
    print(
        f"Current daily token usage: "
        f"{_get_daily_token_usage(checkpoint):,}"
    )
    print(
        f"Existing checkpoint: {output_path}"
    )
    print()

    for question_number, question in enumerate(
        questions,
        start=1,
    ):
        existing_result = _get_existing_question_result(
            checkpoint,
            question.question_id,
        )

        if _all_conditions_successful(
            existing_result
        ):
            print(
                f"[{question_number:04d}/{len(questions)}] "
                f"{question.question_id} — "
                "already complete; skipping."
            )
            continue

        # Check the token budget before starting another condition.
        current_daily_tokens = _get_daily_token_usage(
            checkpoint
        )

        if token_budget_applies and current_daily_tokens >= DAILY_TOKEN_BUDGET:
            print()
            print("=" * 70)
            print("DAILY TOKEN BUDGET REACHED")
            print("=" * 70)
            print(
                f"Recorded today: {current_daily_tokens:,} tokens"
            )
            print(
                f"Budget: {DAILY_TOKEN_BUDGET:,} tokens"
            )
            print(
                "Benchmark checkpoint saved. "
                "Resume on the next day."
            )

            _mark_token_budget_pause(
                checkpoint,
                output_path,
            )

            return checkpoint

        print(
            f"[{question_number:04d}/{len(questions)}] "
            f"Question ID: {question.question_id}"
        )

        conditions = build_condition_inputs(
            question=question,
            bm25_results=artifacts.bm25_results,
            reranked_output=artifacts.reranked_output,
            retrieval_scope=retrieval_scope,
            scoped_retrieval_results=artifacts.scoped_retrieval_results,
            corpus_chunks_by_id=artifacts.corpus_chunks_by_id,
            evidence_k=5,
        )

        if existing_result is not None:
            question_result = existing_result
        else:
            question_result = {
                "question_number": question_number,
                "question_id": question.question_id,
                "document_id": question.document_id,
                "question_text": question.question_text,
                "conditions": {},
            }

        for condition_name in CONDITIONS:
            existing_condition = question_result[
                "conditions"
            ].get(condition_name)

            if (
                isinstance(existing_condition, dict)
                and existing_condition.get("status")
                == "success"
            ):
                print(
                    f"  - {condition_name}: "
                    "already complete; skipping."
                )
                continue

            # Re-check before every individual API condition.
            current_daily_tokens = _get_daily_token_usage(
                checkpoint
            )

            if token_budget_applies and current_daily_tokens >= DAILY_TOKEN_BUDGET:
                print()
                print(
                    "  Daily token budget reached before "
                    f"{condition_name}."
                )

                _upsert_question_result(
                    checkpoint,
                    question_result,
                )

                _recalculate_checkpoint_summary(
                    checkpoint
                )

                _mark_token_budget_pause(
                    checkpoint,
                    output_path,
                )

                return checkpoint

            print(
                f"  - Running {condition_name}...",
                end=" ",
                flush=True,
            )

            try:
                result = run_with_retry(
                    client=client,
                    condition_name=condition_name,
                    question=question.question_text,
                    evidence=conditions[
                        condition_name
                    ]["evidence"],
                    max_retries=max_retries,
                    before_request=before_request,
                )

                question_result[
                    "conditions"
                ][condition_name] = {
                    "status": "success",
                    **result,
                }

                # Record successful response token usage immediately.
                tokens_added = _record_token_usage(
                    checkpoint,
                    result,
                )

                if condition_name in {
                    "vanilla_rag",
                    "eglr_hv",
                }:
                    validation = result[
                        "structured_validation"
                    ]

                    print(
                        "SUCCESS "
                        f"(valid={validation['valid']}, "
                        f"error_type="
                        f"{validation['error_type']}, "
                        f"attempts="
                        f"{result['attempts']}, "
                        f"tokens={tokens_added})"
                    )
                else:
                    print(
                        "SUCCESS "
                        f"(attempts="
                        f"{result['attempts']}, "
                        f"tokens={tokens_added})"
                    )

            except GeminiDailyRequestBudgetReached as exc:
                _upsert_question_result(
                    checkpoint,
                    question_result,
                )
                checkpoint["status"] = "paused_request_budget"
                checkpoint["pause_reason"] = str(exc)
                _recalculate_checkpoint_summary(checkpoint)
                _save_json(output_path, checkpoint)

                print()
                print(str(exc))
                print("Benchmark checkpoint saved for resuming.")
                return checkpoint

            except Exception as exc:
                question_result[
                    "conditions"
                ][condition_name] = {
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }

                print(
                    "ERROR "
                    f"({type(exc).__name__}: {exc})"
                )

            # Save immediately after every condition.
            _upsert_question_result(
                checkpoint,
                question_result,
            )

            _recalculate_checkpoint_summary(
                checkpoint
            )

            _save_json(
                output_path,
                checkpoint,
            )

            # If the successful response itself pushed us to the
            # local budget, stop before another API request.
            if (
                token_budget_applies
                and
                _get_daily_token_usage(checkpoint)
                >= DAILY_TOKEN_BUDGET
            ):
                print()
                print(
                    "=" * 70
                )
                print(
                    "DAILY TOKEN BUDGET REACHED AFTER CONDITION"
                )
                print(
                    "=" * 70
                )
                print(
                    f"Recorded today: "
                    f"{_get_daily_token_usage(checkpoint):,} tokens"
                )
                print(
                    f"Budget: {DAILY_TOKEN_BUDGET:,} tokens"
                )
                print(
                    "Benchmark checkpoint saved. "
                    "Resume on the next day."
                )

                _mark_token_budget_pause(
                    checkpoint,
                    output_path,
                )

                return checkpoint

        _upsert_question_result(
            checkpoint,
            question_result,
        )

        _recalculate_checkpoint_summary(
            checkpoint
        )

        _save_json(
            output_path,
            checkpoint,
        )

    _recalculate_checkpoint_summary(
        checkpoint
    )

    if (
        checkpoint["completed_questions"]
        == len(questions)
        and checkpoint["failed_calls"] == 0
    ):
        checkpoint["status"] = "complete"

    elif checkpoint["failed_calls"] > 0:
        checkpoint["status"] = "completed_with_errors"

    else:
        checkpoint["status"] = "in_progress"

    _save_json(
        output_path,
        checkpoint,
    )

    print()
    print("=" * 70)
    print(
        f"PHASE 11 TASK 4 — {mode.upper()} BENCHMARK FINISHED"
    )
    print("=" * 70)
    print(
        "Questions completed: "
        f"{checkpoint['completed_questions']}/"
        f"{len(questions)}"
    )
    print(
        f"Successful calls: {checkpoint['successful_calls']}"
    )
    print(
        f"Failed calls: {checkpoint['failed_calls']}"
    )
    print(
        "Vanilla RAG valid structured outputs: "
        f"{checkpoint['vanilla_rag_valid_structured_outputs']}/"
        f"{len(questions)}"
    )
    print(
        "EGLR-HV valid structured outputs: "
        f"{checkpoint['eglr_hv_valid_structured_outputs']}/"
        f"{len(questions)}"
    )
    print(
        f"Daily tokens recorded: "
        f"{_get_daily_token_usage(checkpoint):,}"
    )
    if token_budget_applies:
        print(f"Daily token budget (Groq): {DAILY_TOKEN_BUDGET:,}")
    else:
        print("Daily token budget: not applied to this provider")
    print(
        f"Final status: {checkpoint['status']}"
    )
    print(
        f"Results saved to: {output_path}"
    )

    return checkpoint


def parse_arguments() -> argparse.Namespace:
    """Parse benchmark execution options."""

    parser = argparse.ArgumentParser(
        description=(
            "Run Phase 11 Task 4 benchmark comparison."
        )
    )

    parser.add_argument(
        "--mode",
        choices=("smoke", "full"),
        default="smoke",
        help=(
            "smoke = 3 questions; "
            "full = all 924 test questions."
        ),
    )

    parser.add_argument(
        "--retrieval-scope",
        choices=("global", "scoped"),
        default="global",
        help="Retrieval source for RAG evidence; global remains the default.",
    )

    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate selected retrieval evidence without making API calls.",
    )

    parser.add_argument(
        "--match-scoped-pilot",
        action="store_true",
        help=(
            "For a global smoke run, use the exact question IDs and ordering "
            "from the completed scoped reranking pilot."
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        help="Optional checkpoint/result path; relative paths resolve from project root.",
    )

    parser.add_argument(
        "--smoke-size",
        type=int,
        default=3,
        help=(
            "Number of questions in smoke mode."
        ),
    )

    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help=(
            "Maximum retries for transient API errors."
        ),
    )

    return parser.parse_args()


def main() -> None:
    """CLI entry point."""

    args = parse_arguments()

    if args.smoke_size <= 0:
        raise ValueError(
            "--smoke-size must be greater than zero."
        )

    if args.max_retries < 0:
        raise ValueError(
            "--max-retries must be zero or greater."
        )

    if args.match_scoped_pilot and (
        args.mode != "smoke" or args.retrieval_scope != "global"
    ):
        raise ValueError("--match-scoped-pilot is only valid for global smoke mode.")

    artifacts = load_benchmark_artifacts(
        retrieval_scope=args.retrieval_scope,
        benchmark_mode=args.mode,
    )

    if args.mode == "smoke":
        if args.match_scoped_pilot:
            matched_ids = load_scoped_pilot_question_ids(args.smoke_size)
            questions = select_questions_by_ids(artifacts.questions, matched_ids)
        else:
            questions = select_pilot_questions(
                artifacts.questions,
                artifacts.reranked_output,
                pilot_size=args.smoke_size,
            )

        output_path = (
            OUTPUTS_DIR
            / "phase11_task4_smoke_results.json"
        )

    else:
        questions = select_full_questions(
            artifacts.questions,
            artifacts.reranked_output,
        )

        output_path = (
            OUTPUTS_DIR
            / "phase11_task4_full_results.json"
        )

    # Build every prompt input before creating a client or making any API call.
    # For scoped mode this checks that both retrieval paths stay in the target
    # contract and that the selected question IDs align across artifacts.
    document_ids: set[str] = set()
    global_cross_document_counts = {
        "vanilla_rag": 0,
        "eglr_hv": 0,
    }
    global_evidence_counts = {
        "vanilla_rag": 0,
        "eglr_hv": 0,
    }
    for question in questions:
        condition_inputs = build_condition_inputs(
            question=question,
            bm25_results=artifacts.bm25_results,
            reranked_output=artifacts.reranked_output,
            retrieval_scope=args.retrieval_scope,
            scoped_retrieval_results=artifacts.scoped_retrieval_results,
            corpus_chunks_by_id=artifacts.corpus_chunks_by_id,
            evidence_k=5,
        )
        if args.retrieval_scope == "global":
            for condition in ("vanilla_rag", "eglr_hv"):
                evidence = condition_inputs[condition]["evidence"]
                global_evidence_counts[condition] += len(evidence)
                global_cross_document_counts[condition] += sum(
                    1
                    for item in evidence
                    if item.get("document_id") != question.document_id
                )
        if args.retrieval_scope == "scoped":
            document_ids.add(question.document_id)

    if args.retrieval_scope == "scoped":
        print(
            "Scoped retrieval preflight: PASS — "
            f"{len(questions)} questions, {len(document_ids)} contracts, "
            "BM25 and cross-encoder evidence validated against target contracts."
        )

    if args.match_scoped_pilot:
        print(
            "Matched question selection: PASS — exact IDs and order from "
            f"scoped pilot ({len(questions)} questions)."
        )
        for condition, label in (
            ("vanilla_rag", "Global BM25"),
            ("eglr_hv", "Global cross-encoder"),
        ):
            print(
                f"{label} target-contract mismatch in top five: "
                f"{global_cross_document_counts[condition]}/"
                f"{global_evidence_counts[condition]} evidence chunks."
            )

    requested_output_path = args.output
    if requested_output_path is not None and not requested_output_path.is_absolute():
        requested_output_path = PROJECT_ROOT / requested_output_path

    if requested_output_path is not None:
        print(f"Requested result/checkpoint path: {requested_output_path}")

    if args.validate_only:
        print("Validation-only run complete; no API calls were made.")
        return

    client = create_llm_client()

    # Preserve the original Groq checkpoint names. Give other providers
    # separate files so their results cannot mix with Groq's results.

    provider_suffix = (
        ""
        if client.provider == "groq"
        else f"_{client.provider}"
    )

    scope_suffix = "_scoped" if args.retrieval_scope == "scoped" else ""

    if requested_output_path is None:
        output_path = (
            OUTPUTS_DIR
            / f"phase11_task4{provider_suffix}{scope_suffix}_{args.mode}_results.json"
        )
    else:
        output_path = requested_output_path

    run_benchmark(
        mode=args.mode,
        retrieval_scope=args.retrieval_scope,
        questions=questions,
        artifacts=artifacts,
        client=client,
        output_path=output_path,
        max_retries=args.max_retries,
    )


if __name__ == "__main__":
    main()
