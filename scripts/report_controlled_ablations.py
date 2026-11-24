"""Validate saved controlled EGLR-HV ablations without invoking a model."""
from __future__ import annotations
import csv, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
N = 924
REPORT = OUT / "controlled_ablation_report.md"

def load_json(name):
    path = OUT / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing benchmark artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8-sig"))

def load_csv(name):
    with (OUT / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))

def require(ok, message):
    if not ok:
        raise ValueError(message)

def get_ids(rows, label):
    ids = [row.get("question_id") for row in rows]
    require(len(ids) == N and all(isinstance(x, str) and x for x in ids),
            f"{label} must contain {N} valid question IDs.")
    require(len(set(ids)) == N, f"{label} contains duplicate question IDs.")
    return set(ids)

def fmt(value):
    return "N/A" if value is None or value == "" else f"{float(value):.4f}"

def main():
    raw = load_json("phase11_task4_gemini_scoped_full_results.json")
    dense = load_json("phase14_task3_dense_rag_baseline.json")
    bm25 = load_json("phase14_task4_bm25_baseline.json")
    evaluation = load_json("phase14_task5_automated_evaluation.json")
    retrieval = load_csv("phase15_task1_retrieval_ablation.csv")
    reranking = load_csv("phase15_task2_reranking_ablation.csv")
    verification = load_csv("phase15_task3_verification_ablation.csv")

    question_ids = raw.get("benchmark_question_ids")
    require(isinstance(question_ids, list) and len(question_ids) == N
            and len(set(question_ids)) == N,
            "Phase 11 must contain 924 unique question IDs.")
    canonical = set(question_ids)
    require(set(dense.get("question_ids", [])) == canonical,
            "Dense baseline IDs differ from Phase 11.")
    require(get_ids(bm25.get("results", []), "BM25 baseline") == canonical,
            "BM25 baseline IDs differ from Phase 11.")

    eval_rows = evaluation.get("per_question", [])
    for condition in ("zero_shot", "dense_rag", "bm25_rag", "eglr_hv"):
        rows = [row for row in eval_rows if row.get("condition") == condition]
        require(get_ids(rows, f"Phase 14 {condition}") == canonical,
                f"Phase 14 {condition} IDs differ from Phase 11.")

    require(raw.get("status") == dense.get("status") == "complete",
            "A generation artifact is not complete.")
    require(raw.get("retrieval_scope") == dense.get("retrieval_scope") == "scoped",
            "Expected contract-scoped generation artifacts.")
    require(dense.get("evidence_k") == 5, "Dense RAG evidence_k must be five.")
    for key in ("provider", "model", "temperature"):
        require(raw.get(key) == dense.get(key), f"Dense RAG {key} differs.")
    require(evaluation.get("status") == "complete"
            and evaluation.get("benchmark", {}).get("question_count") == N,
            "Phase 14 evaluation incomplete or wrong size.")
    require(len(retrieval) == 3 and len(reranking) == 3,
            "Retrieval/reranking ablations are incomplete.")
    require({r.get("condition") for r in verification}
            == {"Verification OFF", "Verification ON"},
            "Verification ablation must contain OFF and ON.")

    summary = evaluation["summary"]
    gen_lines = []
    for condition, label in (
        ("zero_shot", "Zero-shot"),
        ("dense_rag", "Dense RAG"),
        ("bm25_rag", "BM25 RAG (raw ID: vanilla_rag)"),
        ("eglr_hv", "EGLR-HV"),
    ):
        row = summary[condition]
        tokens = row.get("prompt_tokens")
        token_text = f"{tokens:,}" if isinstance(tokens, int) else "N/A"
        gen_lines.append(
            f"| {label} | {row['questions_evaluated']} | "
            f"{row.get('claims_evaluated', 'N/A')} | "
            f"{fmt(row.get('citation_precision_chunk_overlap'))} | "
            f"{fmt(row.get('citation_recall_answer_span'))} | "
            f"{fmt(row.get('operational_hallucination_rate'))} | {token_text} |"
        )

    retrieval_lines = [
        "| Method | Questions | Recall@5 | Recall@10 | Gold-span recall@10 | MRR |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in retrieval:
        retrieval_lines.append(
            f"| {row['method']} | {row['questions_evaluated']} | "
            f"{fmt(row['Recall@5'])} | {fmt(row['Recall@10'])} | "
            f"{fmt(row['SpanRecall@10'])} | {fmt(row['MRR'])} |"
        )

    rerank_lines = [
        "| Condition | Questions | Recall@5 | Recall@10 | Gold-span recall@10 | MRR |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in reranking:
        rerank_lines.append(
            f"| {row['condition']} | {row['questions_evaluated']} | "
            f"{fmt(row['Recall@5'])} | {fmt(row['Recall@10'])} | "
            f"{fmt(row['SpanRecall@10'])} | {fmt(row['MRR'])} |"
        )

    verify_lines = [
        "| Mode | Claims labeled | Supported | Partial | Unsupported | Unverifiable | Operational unsupported rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in verification:
        verify_lines.append(
            f"| {row['condition']} | {row['nli_labels_generated'] or '0'} | "
            f"{row['supported_claims'] or 'N/A'} | "
            f"{row['partially_supported_claims'] or 'N/A'} | "
            f"{row['unsupported_claims'] or 'N/A'} | "
            f"{row['unverifiable_claims'] or 'N/A'} | "
            f"{fmt(row['operational_hallucination_rate'])} |"
        )

    report = f"""# Controlled ablation report

Generated from saved artifacts by scripts/report_controlled_ablations.py.
No model or API was called. Control validation: PASS.

## Matched generation conditions

- Same {N} contract-scoped questions and question IDs.
- Generator: {raw['provider']} / {raw['model']}; temperature {raw['temperature']}.
- BM25 RAG and EGLR-HV use the same evidence-constrained system prompt and structured output format in src/verification/benchmark.py; retrieved/ranked passages differ.
- Retrieval-based conditions use up to five passages per question. Phase 11 passes five to its input builder; Dense RAG records evidence_k=5. Passage count is controlled, while passage length and total prompt-token count can vary.
- Zero-shot has no evidence and uses a different prompt, so it is contextual rather than prompt-matched to RAG.
- Raw Phase 11 name vanilla_rag refers to the BM25 RAG baseline; Phase 14 calls it bm25_rag.

## Generation and claim metrics

The unsupported rate is automated NLI screening, not human legal correctness.

| Condition | Questions | Claims evaluated | Citation precision | Answer-span citation recall | Operational unsupported rate | Prompt tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(gen_lines)}

## Retrieval-method ablation

Same scoped questions; compares BM25, dense retrieval, and Hybrid RRF.

{chr(10).join(retrieval_lines)}

## Cross-encoder reranking ablation

Same scoped questions; isolates cross-encoder reranking after Hybrid RRF. “Change” is with-reranker minus without-reranker.

{chr(10).join(rerank_lines)}

## Verification annotation ablation

Both rows use the same frozen EGLR-HV answers. OFF omits NLI labels; ON attaches saved automated labels. It does not run a no-verification generator or test answer revision/abstention, so it cannot establish improved answer correctness.

{chr(10).join(verify_lines)}

## Interpretation limits

- Retrieval and reranking metrics evaluate evidence ranking; they do not by themselves show improved generated answers.
- BM25 RAG versus EGLR-HV holds generator, prompt template, temperature, question set, and maximum passage count constant while retrieval/ranking changes.
- Prompt-token totals vary because passage lengths and content vary.
- NLI labels and unsupported rates are automated signals; these artifacts have no human-rated correctness labels.
- This report validates existing files; it does not rerun benchmarks or change source outputs.

## Source artifacts

- outputs/phase11_task4_gemini_scoped_full_results.json
- outputs/phase14_task3_dense_rag_baseline.json
- outputs/phase14_task4_bm25_baseline.json
- outputs/phase14_task5_automated_evaluation.json
- outputs/phase15_task1_retrieval_ablation.csv
- outputs/phase15_task2_reranking_ablation.csv
- outputs/phase15_task3_verification_ablation.csv
"""
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report, encoding="utf-8")
    print(f"Control checks: PASS ({N} matched questions)")
    print(f"Generator: {raw['provider']} / {raw['model']}; temperature {raw['temperature']}")
    print("Evidence budget: up to 5 passages per retrieval-based condition")
    print(f"Report: {REPORT}")

if __name__ == "__main__":
    main()
