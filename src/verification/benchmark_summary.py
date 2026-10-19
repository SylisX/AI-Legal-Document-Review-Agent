"""Print a readable summary of a Phase 11 Task 4 benchmark checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, median
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "outputs"
    / "phase11_task4_gemini_scoped_full_results.json"
)


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark result file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("Benchmark result must be a JSON object.")

    return data


def parse_answer(raw_content: Any) -> Any:
    """Parse structured answers when possible; preserve plain text otherwise."""
    if not isinstance(raw_content, str):
        return raw_content

    try:
        return json.loads(raw_content)
    except json.JSONDecodeError:
        return raw_content


def print_answer(answer: Any, max_claims: int) -> None:
    if isinstance(answer, str):
        print(answer.strip() or "[No answer text]")
        return

    if not isinstance(answer, dict):
        print(str(answer) if answer is not None else "[No answer]")
        return

    summary = answer.get("review_summary")
    if isinstance(summary, str) and summary.strip():
        print(f"Summary: {summary.strip()}")

    claims = answer.get("atomic_claims")
    if isinstance(claims, list) and claims:
        print("Claims:")
        for index, claim in enumerate(claims[:max_claims], start=1):
            if isinstance(claim, dict):
                claim_text = claim.get("claim", "[Claim text unavailable]")
                evidence_ids = claim.get("cited_evidence_ids", [])
                print(f"  {index}. {claim_text}")
                if isinstance(evidence_ids, list) and evidence_ids:
                    print(f"     Evidence IDs: {', '.join(map(str, evidence_ids))}")
                else:
                    print("     Evidence IDs: none listed")
            else:
                print(f"  {index}. {claim}")

        if len(claims) > max_claims:
            print(f"  ... {len(claims) - max_claims} additional claims omitted.")

    citations = answer.get("cited_evidence_ids")
    if isinstance(citations, list):
        print(f"Cited evidence IDs: {len(citations)}")


def condition_stats(rows: list[dict[str, Any]], condition_name: str) -> dict[str, Any]:
    statuses: dict[str, int] = {}
    latencies: list[float] = []
    prompt_tokens = 0
    completion_tokens = 0

    for row in rows:
        conditions = row.get("conditions", {})
        result = conditions.get(condition_name, {}) if isinstance(conditions, dict) else {}
        if not isinstance(result, dict):
            continue

        status = str(result.get("status", "missing"))
        statuses[status] = statuses.get(status, 0) + 1

        latency = result.get("latency_seconds")
        if isinstance(latency, (int, float)):
            latencies.append(float(latency))

        prompt = result.get("prompt_tokens", 0)
        completion = result.get("completion_tokens", 0)
        if isinstance(prompt, int):
            prompt_tokens += prompt
        if isinstance(completion, int):
            completion_tokens += completion

    return {
        "statuses": statuses,
        "latencies": latencies,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print a readable summary and sample answers from a benchmark run."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Benchmark JSON path. Defaults to the completed Gemini scoped full run.",
    )
    parser.add_argument(
        "--examples",
        type=int,
        default=4,
        help="Number of question examples to print (default: 4).",
    )
    parser.add_argument(
        "--max-claims",
        type=int,
        default=3,
        help="Maximum claims to display per structured answer (default: 3).",
    )
    args = parser.parse_args()

    if args.examples < 1:
        raise ValueError("--examples must be at least 1.")
    if args.max_claims < 1:
        raise ValueError("--max-claims must be at least 1.")

    data = load_json(args.input)
    rows = data.get("results")

    if not isinstance(rows, list):
        raise ValueError("Benchmark JSON does not contain a results list.")

    conditions = data.get("conditions", [])
    if not isinstance(conditions, list) or not conditions:
        conditions = ["zero_shot", "vanilla_rag", "eglr_hv"]

    print("BENCHMARK SUMMARY")
    print(f"Input file:       {args.input}")
    print(f"Status:           {data.get('status', 'not recorded')}")
    print(f"Mode:             {data.get('mode', 'not recorded')}")
    print(f"Retrieval scope:  {data.get('retrieval_scope', 'not recorded')}")
    print(f"Provider/model:   {data.get('provider', '?')} / {data.get('model', '?')}")
    print(f"Questions saved:  {len(rows)}")
    print(f"Questions done:   {data.get('completed_questions', 'not recorded')}")
    print(f"Successful calls:{data.get('successful_calls', 'not recorded')}")
    print(f"Failed calls:     {data.get('failed_calls', 'not recorded')}")

    print("\nCONDITION SUMMARY")
    for condition_name in conditions:
        stats = condition_stats(rows, str(condition_name))
        latency_values = stats["latencies"]
        statuses = ", ".join(
            f"{status}={count}" for status, count in sorted(stats["statuses"].items())
        ) or "no rows"

        print(f"\n{condition_name}:")
        print(f"  Results:           {statuses}")
        if latency_values:
            print(f"  Mean latency:      {mean(latency_values):.3f} seconds")
            print(f"  Median latency:    {median(latency_values):.3f} seconds")
        print(f"  Prompt tokens:     {stats['prompt_tokens']:,}")
        print(f"  Completion tokens: {stats['completion_tokens']:,}")

    print("\nQUESTION AND ANSWER EXAMPLES")
    for row in rows[: args.examples]:
        if not isinstance(row, dict):
            continue

        print("\n" + "-" * 76)
        print(f"Question ID: {row.get('question_id', 'unknown')}")
        print(f"Document ID: {row.get('document_id', 'unknown')}")
        print(f"Question: {row.get('question_text', '[Question unavailable]')}")

        row_conditions = row.get("conditions", {})
        if not isinstance(row_conditions, dict):
            print("No condition results found for this question.")
            continue

        for condition_name in conditions:
            result = row_conditions.get(condition_name)
            print(f"\n[{condition_name}]")

            if not isinstance(result, dict):
                print("No result recorded.")
                continue

            print(f"Status: {result.get('status', 'unknown')}")
            if result.get("status") != "success":
                error = result.get("error")
                if error:
                    print(f"Error: {error}")
                continue

            answer = parse_answer(result.get("raw_content"))
            print_answer(answer, max_claims=args.max_claims)

    print("\n" + "=" * 76)
    print("SUMMARY COMPLETE")
    print("=" * 76)


if __name__ == "__main__":
    main()