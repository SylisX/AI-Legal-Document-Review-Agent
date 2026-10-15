"""Rerank scoped hybrid candidates without changing global benchmark outputs."""

from __future__ import annotations

import random
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SCOPE_DIR = OUTPUTS_DIR / "phase11_task4_scope_experiment"

SCOPED_RESULTS_PATH = SCOPE_DIR / "per_query_results.json"
SCOPED_PILOT_PATH = OUTPUTS_DIR / "phase11_task4_scoped_pilot_results.json"
CORPUS_PATH = OUTPUTS_DIR / "bm25_benchmark_corpus.json"
GLOBAL_RERANKED_PATH = OUTPUTS_DIR / "phase7_task2_reranked_per_query.json"

EXPECTED_QUESTION_COUNT = 924
TOP_RERANKED = 30
TOP_EVIDENCE = 5


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required input not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_records(mode: str, pilot_size: int) -> list[dict[str, Any]]:
    data = load_json(SCOPED_RESULTS_PATH)
    records = data.get("results") if isinstance(data, dict) else data

    if not isinstance(records, list) or not records:
        raise ValueError("Scoped retrieval file must contain result records.")

    records_by_id: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Every scoped retrieval record must be an object.")

        question_id = record.get("question_id")
        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError("A scoped retrieval record is missing question_id.")
        if question_id in records_by_id:
            raise ValueError(f"Duplicate question_id: {question_id}")

        records_by_id[question_id] = record

    if mode == "full":
        if len(records) != EXPECTED_QUESTION_COUNT:
            raise ValueError(
                f"Expected {EXPECTED_QUESTION_COUNT} questions; "
                f"found {len(records)}."
            )
        return records

    global_records = load_json(GLOBAL_RERANKED_PATH)

    if not isinstance(global_records, list) or not global_records:
        raise ValueError(
            "The Phase 7 reranked artifact must contain question records."
        )

    global_order: dict[str, int] = {}
    for index, item in enumerate(global_records):
        if isinstance(item, dict):
            question_id = item.get("question_id")
            if isinstance(question_id, str):
                global_order.setdefault(question_id, index)

    grouped_by_document: dict[str, list[dict[str, Any]]] = {}
    for question_id in global_order:
        record = records_by_id.get(question_id)
        if record is None:
            raise ValueError(
                "Pilot question is missing from scoped retrieval results: "
                f"{question_id}"
            )

        document_id = record.get("document_id")
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError(f"{question_id} has no document_id.")

        grouped_by_document.setdefault(document_id, []).append(record)

    if len(grouped_by_document) < pilot_size:
        raise ValueError(
            f"Only {len(grouped_by_document)} distinct contracts are available; "
            f"cannot select {pilot_size}."
        )

    rng = random.Random(42)
    selected_documents = rng.sample(
        sorted(grouped_by_document),
        pilot_size,
    )
    selected = [
        rng.choice(grouped_by_document[document_id])
        for document_id in selected_documents
    ]
    selected.sort(
        key=lambda record: global_order[record["question_id"]]
    )

    return selected


def load_corpus(path: Path) -> dict[str, dict[str, Any]]:
    data = load_json(path)
    chunks = data.get("chunks") if isinstance(data, dict) else None

    if not isinstance(chunks, list) or not chunks:
        raise ValueError("The BM25 corpus must contain a chunks list.")

    chunks_by_id: dict[str, dict[str, Any]] = {}
    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise ValueError(f"Corpus chunk {index} must be an object.")

        chunk_id = chunk.get("chunk_id")
        document_id = chunk.get("document_id")
        text = chunk.get("text")

        if not all(
            isinstance(value, str) and value.strip()
            for value in (chunk_id, document_id, text)
        ):
            raise ValueError(
                f"Corpus chunk {index} needs chunk_id, document_id, and text."
            )
        if chunk_id in chunks_by_id:
            raise ValueError(f"Duplicate corpus chunk_id: {chunk_id}")

        chunks_by_id[chunk_id] = chunk

    return chunks_by_id


def prepare_candidates(
    record: dict[str, Any],
    chunks_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    question_id = record["question_id"]
    document_id = record.get("document_id")
    question_text = record.get("question_text")

    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError(f"{question_id} has no document_id.")
    if not isinstance(question_text, str) or not question_text.strip():
        raise ValueError(f"{question_id} has no question_text.")

    methods = record.get("methods")
    scoped_hybrid = methods.get("scoped_hybrid") if isinstance(methods, dict) else None
    top_50 = (
        scoped_hybrid.get("top_50")
        if isinstance(scoped_hybrid, dict)
        else None
    )
    if not isinstance(top_50, list) or not top_50:
        raise ValueError(f"{question_id} has no scoped hybrid candidates.")

    candidates = []
    seen_ids: set[str] = set()

    for item in top_50:
        if not isinstance(item, dict):
            raise ValueError(f"{question_id} has an invalid candidate record.")

        chunk_id = item.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(f"{question_id} has an invalid candidate chunk_id.")
        if chunk_id in seen_ids:
            raise ValueError(f"{question_id} has a duplicate candidate chunk_id.")
        seen_ids.add(chunk_id)

        if item.get("document_id") != document_id:
            raise ValueError(
                f"Scope violation: {chunk_id} is not from {document_id}."
            )

        chunk = chunks_by_id.get(chunk_id)
        if chunk is None:
            raise ValueError(f"Candidate is missing from the corpus: {chunk_id}")
        if chunk.get("document_id") != document_id:
            raise ValueError(
                f"Corpus scope violation: {chunk_id} is not from {document_id}."
            )

        candidates.append(
            {
                "chunk_id": chunk_id,
                "document_id": document_id,
                "text": chunk["text"],
                "retrieval_rank": item.get("rank"),
                "retrieval_score": item.get("score"),
                "document_title": chunk.get("document_title"),
                "paragraph_index": chunk.get("paragraph_index"),
            }
        )

    return candidates


def validate_inputs(mode: str, pilot_size: int) -> tuple[int, int]:
    """Validate question and contract alignment without loading a model."""
    records = load_records(mode, pilot_size)
    chunks_by_id = load_corpus(CORPUS_PATH)

    candidate_count = 0
    for record in records:
        candidate_count += len(prepare_candidates(record, chunks_by_id))

    return len(records), candidate_count


def run_experiment(
    *,
    mode: str,
    pilot_size: int,
    device: str,
    batch_size: int,
    output_path: Path,
    overwrite: bool,
) -> dict[str, Any]:
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite {output_path}. Choose another --output "
            "or pass --overwrite."
        )

    # Import only for an actual reranking run. Validation-only mode needs no
    # model libraries or model weights.
    from src.reranking.cross_encoder_reranker import CrossEncoderReranker

    records = load_records(mode, pilot_size)
    chunks_by_id = load_corpus(CORPUS_PATH)
    reranker = CrossEncoderReranker(device=device)

    results = []
    for number, record in enumerate(records, start=1):
        question_id = record["question_id"]
        candidates = prepare_candidates(record, chunks_by_id)

        scored = reranker.score_candidates(
            query=record["question_text"],
            candidates=candidates,
            batch_size=batch_size,
        )
        ranked = sorted(
            scored,
            key=lambda item: (
                -float(item["cross_encoder_score"]),
                int(item["retrieval_rank"]),
                item["chunk_id"],
            ),
        )

        for rank, item in enumerate(ranked, start=1):
            item["cross_encoder_rank"] = rank
            if item["document_id"] != record["document_id"]:
                raise AssertionError(
                    f"Cross-document result after reranking: {question_id}"
                )

        results.append(
            {
                "question_number": number,
                "question_id": question_id,
                "document_id": record["document_id"],
                "question_text": record["question_text"],
                "retrieval_scope": "document",
                "input_candidate_count": len(candidates),
                "input_candidate_ids": [
                    item["chunk_id"] for item in candidates
                ],
                "reranked_candidate_count": len(ranked),
                "top_30": ranked[:TOP_RERANKED],
                "top_5_evidence": ranked[:TOP_EVIDENCE],
            }
        )

        print(
            f"[{number:03d}/{len(records):03d}] {question_id}: "
            f"{len(candidates)} scoped candidates; "
            "no cross-document results."
        )

    artifact = {
        "schema_version": "phase11-scoped-cross-encoder-v1",
        "phase": 11,
        "task": 4,
        "experiment": "contract_scoped_hybrid_then_cross_encoder",
        "status": "completed",
        "mode": mode,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": reranker.model_name,
        "device": reranker.device,
        "question_count": len(results),
        "all_candidates_from_requested_document": True,
        "global_phase6_phase7_artifacts_modified": False,
        "results": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(artifact, file, indent=2, ensure_ascii=False)
    temporary_path.replace(output_path)

    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Rerank document-scoped hybrid candidates in a separate "
            "experiment."
        )
    )
    parser.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--pilot-size", type=int, default=5)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.pilot_size <= 0 or args.batch_size <= 0:
        raise ValueError("pilot-size and batch-size must be positive.")

    output_name = (
        "scoped_reranked_pilot.json"
        if args.mode == "pilot"
        else "scoped_reranked_full.json"
    )
    output_path = args.output or (SCOPE_DIR / output_name)
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    if args.validate_only:
        question_count, candidate_count = validate_inputs(
            args.mode, args.pilot_size
        )
        print("Input validation: PASS")
        print(f"Questions checked: {question_count}")
        print(f"Scoped candidates checked: {candidate_count}")
        print("Cross-document candidates: 0")
        print("No model was loaded and no files were written.")
        return

    artifact = run_experiment(
        mode=args.mode,
        pilot_size=args.pilot_size,
        device=args.device,
        batch_size=args.batch_size,
        output_path=output_path,
        overwrite=args.overwrite,
    )
    print(f"Scoped reranking complete: {artifact['question_count']} questions")
    print(f"Results: {output_path}")


if __name__ == "__main__":
    main()