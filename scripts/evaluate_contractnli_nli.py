"""Evaluate the project's MNLI checkpoint on the official ContractNLI test split.

This is an evidence-window classification benchmark, not an end-to-end review test.
Positive cases use gold annotated evidence spans (oracle evidence); non-evidence
sentence windows are deterministically sampled and labeled Neutral.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "benchmark" / "contract-nli.zip"
DEFAULT_REPORT = ROOT / "outputs" / "contractnli_nli_test_report.json"
DEFAULT_PREDICTIONS = ROOT / "outputs" / "contractnli_nli_test_predictions.csv"
DEFAULT_MODEL = "FacebookAI/roberta-large-mnli"
LABELS = ("ENTAILMENT", "CONTRADICTION", "NEUTRAL")
CHOICE_MAP = {"Entailment": "ENTAILMENT", "Contradiction": "CONTRADICTION", "NotMentioned": "NEUTRAL"}


def load_data(path: Path) -> dict[str, Any]:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            matches = [name for name in archive.namelist() if name.endswith("/test.json")]
            if len(matches) != 1:
                raise ValueError(f"Expected one ContractNLI test.json; found {matches}")
            return json.loads(archive.read(matches[0]))
    return json.loads(path.read_text(encoding="utf-8"))


def make_examples(data: dict[str, Any], negatives_per_case: int, seed: int):
    rng = random.Random(seed)
    rows = []
    cases = missing_gold = gold_count = neutral_count = 0
    for document in data["documents"]:
        annotation_sets = document.get("annotation_sets") or []
        if not annotation_sets:
            continue
        annotations = annotation_sets[0]["annotations"]
        spans = document["spans"]
        text = document["text"]
        for hyp_id, annotation in annotations.items():
            target = CHOICE_MAP[annotation["choice"]]
            gold_indices = sorted(set(annotation.get("spans", [])))
            if target != "NEUTRAL" and not gold_indices:
                missing_gold += 1
                continue
            cases += 1
            common = {
                "document_id": document["id"],
                "file_name": document.get("file_name", ""),
                "hypothesis_id": hyp_id,
                "hypothesis": data["labels"][hyp_id]["hypothesis"],
            }
            for span_index in gold_indices:
                start, end = spans[span_index]
                premise = text[start:end].strip()
                if premise:
                    rows.append({**common, "span_index": span_index, "is_gold_evidence": True,
                                 "target": target, "premise": premise})
                    gold_count += 1
            gold_set = set(gold_indices)
            candidates = [i for i in range(len(spans)) if i not in gold_set]
            selected = sorted(rng.sample(candidates, min(negatives_per_case, len(candidates))))
            for span_index in selected:
                start, end = spans[span_index]
                premise = text[start:end].strip()
                if premise:
                    rows.append({**common, "span_index": span_index, "is_gold_evidence": False,
                                 "target": "NEUTRAL", "premise": premise})
                    neutral_count += 1
    return rows, {
        "contract_hypothesis_cases": cases,
        "gold_evidence_windows": gold_count,
        "sampled_neutral_windows": neutral_count,
        "positive_cases_missing_gold_evidence": missing_gold,
        "negatives_per_case": negatives_per_case,
        "sampling_seed": seed,
    }


def label_indices(model):
    raw = {int(i): str(label).upper() for i, label in model.config.id2label.items()}
    result = {}
    for i, label in raw.items():
        for expected in LABELS:
            if expected in label:
                result[expected] = i
    if set(result) != set(LABELS):
        raise RuntimeError(f"Unexpected model label map: {raw}")
    return result


def score(rows, model_name, batch_size, device_name):
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    device = torch.device(device_name)
    if device.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 1))
    print(f"Loading {model_name} on {device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
    model.eval()
    indices = label_indices(model)
    results = []
    with torch.inference_mode():
        for offset in range(0, len(rows), batch_size):
            batch = rows[offset:offset + batch_size]
            encoded = tokenizer(
                [r["premise"] for r in batch],
                [r["hypothesis"] for r in batch],
                return_tensors="pt", padding=True, truncation=True, max_length=512,
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            probs = torch.softmax(model(**encoded).logits, dim=-1).cpu()
            for row, vector in zip(batch, probs):
                values = {label: float(vector[index]) for label, index in indices.items()}
                ent, con = values["ENTAILMENT"], values["CONTRADICTION"]
                pred = "ENTAILMENT" if ent >= .5 and ent >= con else (
                    "CONTRADICTION" if con >= .5 and con > ent else "NEUTRAL"
                )
                results.append({**row, "prediction": pred, **{
                    f"{label.lower()}_score": values[label] for label in LABELS
                }})
            done = min(offset + len(batch), len(rows))
            print(f"Scored {done:,}/{len(rows):,} sentence-evidence pairs", flush=True)
    return results


def metrics(rows):
    matrix = {actual: {pred: 0 for pred in LABELS} for actual in LABELS}
    counts = Counter(r["target"] for r in rows)
    for row in rows:
        matrix[row["target"]][row["prediction"]] += 1
    report = {}
    f1s = []
    for label in LABELS:
        tp = matrix[label][label]
        fp = sum(matrix[o][label] for o in LABELS if o != label)
        fn = sum(matrix[label][o] for o in LABELS if o != label)
        p = tp / (tp + fp) if tp + fp else 0
        r = tp / (tp + fn) if tp + fn else 0
        f = 2 * p * r / (p + r) if p + r else 0
        report[label] = {"support": counts[label], "precision": p, "recall": r, "f1": f}
        f1s.append(f)
    n = len(rows)
    correct = sum(row["target"] == row["prediction"] for row in rows)
    return {
        "examples": n, "accuracy": correct / n if n else 0,
        "macro_f1": statistics.mean(f1s) if f1s else 0,
        "class_distribution": dict(counts), "per_class": report,
        "confusion_matrix_rows_actual_columns_predicted": matrix,
    }


def case_metrics(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(str(row["document_id"]), row["hypothesis_id"])].append(row)
    cases = []
    for (doc_id, hyp_id), group in grouped.items():
        positive = next((r for r in group if r["is_gold_evidence"]), None)
        target = positive["target"] if positive else "NEUTRAL"
        ent = max(r["entailment_score"] for r in group)
        con = max(r["contradiction_score"] for r in group)
        pred = "ENTAILMENT" if ent >= .5 and ent >= con else (
            "CONTRADICTION" if con >= .5 and con > ent else "NEUTRAL"
        )
        cases.append({"document_id": doc_id, "hypothesis_id": hyp_id,
                      "target": target, "prediction": pred})
    return {"contract_hypothesis_cases": len(cases), **metrics(cases)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Official zip or test.json")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--negatives-per-case", type=int, default=5)
    parser.add_argument("--seed", type=int, default=18)
    parser.add_argument("--max-per-class", type=int, default=None,
                        help="Optional deterministic balanced pilot cap per NLI class; omit for full evaluation")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    args = parser.parse_args()
    if args.batch_size < 1 or args.negatives_per_case < 1:
        parser.error("batch-size and negatives-per-case must be positive")
    if not args.data.exists():
        parser.error(f"Dataset missing: {args.data}. Download from https://github.com/stanfordnlp/contract-nli")
    data = load_data(args.data)
    rows, protocol_counts = make_examples(data, args.negatives_per_case, args.seed)
    sample_info = {"mode": "full evidence-window test split"}
    if args.max_per_class is not None:
        if args.max_per_class < 1:
            parser.error("max-per-class must be positive")
        rng = random.Random(args.seed + 1)
        sampled = []
        before = Counter(row["target"] for row in rows)
        for label in LABELS:
            class_rows = [row for row in rows if row["target"] == label]
            sampled.extend(rng.sample(class_rows, min(args.max_per_class, len(class_rows))))
        rng.shuffle(sampled)
        rows = sampled
        sample_info = {
            "mode": "stratified balanced pilot sample from official test evidence windows",
            "maximum_per_class": args.max_per_class,
            "available_windows_by_class": dict(before),
            "evaluated_windows_by_class": dict(Counter(row["target"] for row in rows)),
            "sampling_seed": args.seed + 1,
        }
    if not rows:
        raise RuntimeError("No evidence windows found")
    predictions = score(rows, args.model, args.batch_size, args.device)
    pair_metrics = metrics(predictions)
    aggregated = None if args.max_per_class is not None else case_metrics(predictions)
    report = {
        "benchmark": "ContractNLI", "split": "official test",
        "dataset_source": "https://github.com/stanfordnlp/contract-nli",
        "dataset_license": "CC BY 4.0; cite Koreeda and Manning (2021)",
        "model": args.model,
        "decision_policy": "ENTAILMENT if entailment >= 0.50 and >= contradiction; "
                           "CONTRADICTION if contradiction >= 0.50 and > entailment; otherwise NEUTRAL.",
        "evaluation_protocol": (
            "Evidence-window evaluation: use gold annotated evidence spans for entailment/contradiction "
            "cases, and sample up to N other sentence spans per contract-hypothesis case as Neutral. "
            "NotMentioned cases use sampled sentence spans only. Positive cases therefore use oracle "
            "evidence; this is not retrieval, full-document, or end-to-end EGLR-HV evaluation."
        ),
        "protocol_counts": protocol_counts,
        "evaluation_sample": sample_info,
        "evidence_window_metrics": pair_metrics,
        "hypothesis_case_metrics_max_window_aggregation": aggregated,
        "limitations": [
            "Gold positive evidence is supplied, so retrieval quality is not measured.",
            "Neutral windows are sampled, not exhaustively evaluated.",
            "ContractNLI contains NDAs and fixed hypotheses; results do not establish general contract-review accuracy.",
            "This does not evaluate human correctness of EGLR-HV-generated answers.",
        ] + ([
            "The class-balanced pilot is small and not prevalence-weighted; its accuracy is not an estimate of full-test performance."
        ] if args.max_per_class is not None else []),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    columns = ["document_id", "file_name", "hypothesis_id", "hypothesis", "span_index",
               "is_gold_evidence", "target", "prediction", "entailment_score",
               "contradiction_score", "neutral_score", "premise"]
    with args.predictions.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(predictions)

    print("\nContractNLI official test: evidence-window classification")
    print(f"Model: {args.model}")
    print(f"Contract-hypothesis cases: {protocol_counts['contract_hypothesis_cases']:,}")
    print(f"Gold evidence windows: {protocol_counts['gold_evidence_windows']:,}")
    print(f"Sampled neutral windows: {protocol_counts['sampled_neutral_windows']:,}")
    print("\nPairwise window metrics")
    print(f"Accuracy {pair_metrics['accuracy']:.4f} | Macro-F1 {pair_metrics['macro_f1']:.4f}")
    for label in LABELS:
        item = pair_metrics["per_class"][label]
        print(f"{label:14} P={item['precision']:.4f} R={item['recall']:.4f} "
              f"F1={item['f1']:.4f} n={item['support']}")
    if aggregated is not None:
        print("\nHypothesis-case metrics (max-window aggregation; exploratory)")
        print(f"Accuracy {aggregated['accuracy']:.4f} | Macro-F1 {aggregated['macro_f1']:.4f}")
    else:
        print("\nHypothesis-case aggregation omitted for the class-balanced pilot sample.")
    print(f"Report: {args.report}")
    print(f"Predictions: {args.predictions}")


if __name__ == "__main__":
    sys.exit(main())

