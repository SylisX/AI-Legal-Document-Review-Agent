import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import BertTokenizer


# ============================================================
# Phase 8 Task 4 — Local ONNX CPU Verification
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models" / "phase8_legalbert_onnx"
MODEL_PATH = MODEL_DIR / "model.onnx"
LABEL_PATH = MODEL_DIR / "label_classes.json"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "phase8_task4_onnx_local_verification"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULT_PATH = OUTPUT_DIR / "phase8_task4_local_verification.json"


# ------------------------------------------------------------
# 1. Required files
# ------------------------------------------------------------

required_files = [
    MODEL_PATH,
    MODEL_DIR / "config.json",
    LABEL_PATH,
    MODEL_DIR / "tokenizer.json",
    MODEL_DIR / "tokenizer_config.json",
]

print("=" * 70)
print("PHASE 8 TASK 4 — LOCAL ONNX CPU VERIFICATION")
print("=" * 70)

print("\n[1] Checking required files...")

file_results = {}

for path in required_files:
    exists = path.exists()
    file_results[path.name] = exists
    print(f"{path.name}: {'PASS' if exists else 'FAIL'}")

if not all(file_results.values()):
    raise FileNotFoundError("One or more required ONNX deployment files are missing.")

print("Required files: PASS")


# ------------------------------------------------------------
# 2. ONNX Runtime
# ------------------------------------------------------------

print("\n[2] Checking ONNX Runtime...")

print(f"ONNX Runtime version: {ort.__version__}")

available_providers = ort.get_available_providers()
print(f"Available providers: {available_providers}")

if "CPUExecutionProvider" not in available_providers:
    raise RuntimeError("CPUExecutionProvider is not available.")

print("CPUExecutionProvider availability: PASS")


# ------------------------------------------------------------
# 3. Load tokenizer
# ------------------------------------------------------------

print("\n[3] Loading Legal-BERT tokenizer...")

# The local ONNX package does not contain vocab.txt.
# Use the same Legal-BERT tokenizer used during model development.
tokenizer = BertTokenizer.from_pretrained(
    "nlpaueb/legal-bert-base-uncased"
)

print(f"Tokenizer: {tokenizer.__class__.__name__}")
print(f"Vocabulary size: {tokenizer.vocab_size}")

if tokenizer.vocab_size != 30522:
    raise RuntimeError(
        f"Unexpected tokenizer vocabulary size: {tokenizer.vocab_size}"
    )

print("Tokenizer verification: PASS")


# ------------------------------------------------------------
# 4. Load ONNX model using CPU
# ------------------------------------------------------------

print("\n[4] Loading ONNX model with CPUExecutionProvider...")

session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"],
)

active_providers = session.get_providers()

print(f"Active providers: {active_providers}")

if active_providers != ["CPUExecutionProvider"]:
    raise RuntimeError(
        f"Unexpected active providers: {active_providers}"
    )

print("ONNX CPU session: PASS")


# ------------------------------------------------------------
# 5. Inspect model inputs
# ------------------------------------------------------------

print("\n[5] Inspecting ONNX model inputs...")

model_inputs = session.get_inputs()

input_names = [item.name for item in model_inputs]

for item in model_inputs:
    print(
        f"{item.name}: "
        f"shape={item.shape}, "
        f"type={item.type}"
    )

expected_inputs = {
    "input_ids",
    "attention_mask",
    "token_type_ids",
}

if set(input_names) != expected_inputs:
    raise RuntimeError(
        f"Unexpected model inputs: {input_names}"
    )

print("Model input verification: PASS")


# ------------------------------------------------------------
# 6. Real legal clause
# ------------------------------------------------------------

print("\n[6] Preparing real legal clause...")

legal_clause = (
    "This Agreement shall be construed and enforced and interpreted "
    "in accordance with and governed by the laws of the Commonwealth "
    "of Massachusetts without reference to principles of conflicts of law."
)

print(f"Clause:\n{legal_clause}")


# ------------------------------------------------------------
# 7. Tokenization
# ------------------------------------------------------------

encoded = tokenizer(
    legal_clause,
    return_tensors="np",
    truncation=True,
    padding=True,
    max_length=512,
)

feeds = {
    name: encoded[name]
    for name in input_names
    if name in encoded
}

print("\nTokenized input shapes:")

for name, value in feeds.items():
    print(f"{name}: {value.shape}")

if set(feeds.keys()) != expected_inputs:
    raise RuntimeError(
        f"Missing required model inputs: {expected_inputs - set(feeds.keys())}"
    )

print("Tokenization/input preparation: PASS")


# ------------------------------------------------------------
# 8. Local CPU inference
# ------------------------------------------------------------

print("\n[7] Running ONNX inference on local CPU...")

outputs = session.run(None, feeds)

if not outputs:
    raise RuntimeError("ONNX Runtime returned no outputs.")

logits = outputs[0]

print(f"Output shape: {logits.shape}")

if logits.shape != (1, 41):
    raise RuntimeError(
        f"Expected output shape (1, 41), received {logits.shape}"
    )

print("41-class output: PASS")
print("Local CPU inference: PASS")


# ------------------------------------------------------------
# 9. Convert logits to multi-label probabilities
# ------------------------------------------------------------

print("\n[8] Computing multi-label probabilities...")

probabilities = 1.0 / (1.0 + np.exp(-logits[0]))

print(
    f"Probability range: "
    f"{probabilities.min():.6f} - {probabilities.max():.6f}"
)


# ------------------------------------------------------------
# 10. Load label mapping
# ------------------------------------------------------------

print("\n[9] Loading 41-class label mapping...")

with open(LABEL_PATH, "r", encoding="utf-8") as f:
    label_data = json.load(f)


# Support the expected label_classes.json structure.
if isinstance(label_data, list):
    labels = label_data

elif isinstance(label_data, dict):
    if "labels" in label_data:
        labels = label_data["labels"]
    elif "id2label" in label_data:
        id2label = label_data["id2label"]
        labels = [
            id2label[str(i)] if str(i) in id2label else id2label[i]
            for i in range(len(id2label))
        ]
    else:
        # Handle dictionaries whose keys are numeric class IDs.
        try:
            labels = [
                label_data[str(i)]
                if str(i) in label_data
                else label_data[i]
                for i in range(len(label_data))
            ]
        except (KeyError, TypeError):
            raise RuntimeError(
                "Could not determine label mapping structure."
            )
else:
    raise RuntimeError("Unsupported label_classes.json format.")

if len(labels) != 41:
    raise RuntimeError(
        f"Expected 41 labels, found {len(labels)}"
    )

print(f"Number of labels: {len(labels)}")
print("Label mapping: PASS")


# ------------------------------------------------------------
# 11. Top predictions
# ------------------------------------------------------------

top_indices = np.argsort(probabilities)[::-1][:10]

print("\nTop 10 predicted classes:")

top_predictions = []

for rank, index in enumerate(top_indices, start=1):
    label = labels[int(index)]
    probability = float(probabilities[index])

    print(
        f"{rank:2d}. "
        f"Class {int(index):2d} | "
        f"{label} | "
        f"Probability: {probability:.6f}"
    )

    top_predictions.append(
        {
            "rank": rank,
            "class_index": int(index),
            "label": label,
            "probability": probability,
        }
    )


# ------------------------------------------------------------
# 12. Known CUAD label check
# ------------------------------------------------------------

governing_law_index = 13

governing_law_probability = float(
    probabilities[governing_law_index]
)

governing_law_rank = int(
    np.where(
        np.argsort(probabilities)[::-1] == governing_law_index
    )[0][0]
) + 1

print("\nKnown CUAD label check:")
print(f"Governing Law class index: {governing_law_index}")
print(
    f"Governing Law probability: "
    f"{governing_law_probability:.6f}"
)
print(f"Governing Law rank: {governing_law_rank}")


# ------------------------------------------------------------
# 13. Save verification result
# ------------------------------------------------------------

result = {
    "phase": 8,
    "task": 4,
    "verification": "local_cpu_onnx",
    "status": "PASS",

    "onnx_runtime_version": ort.__version__,
    "active_providers": active_providers,

    "model_path": str(
        MODEL_PATH.relative_to(PROJECT_ROOT)
    ),

    "tokenizer": "nlpaueb/legal-bert-base-uncased",
    "tokenizer_vocab_size": tokenizer.vocab_size,

    "input_names": input_names,
    "input_shapes": {
        name: list(value.shape)
        for name, value in feeds.items()
    },

    "output_shape": list(logits.shape),
    "num_classes": int(logits.shape[1]),

    "legal_clause": legal_clause,

    "top_predictions": top_predictions,

    "governing_law": {
        "class_index": governing_law_index,
        "probability": governing_law_probability,
        "rank": governing_law_rank,
    },

    "checks": {
        "required_files": "PASS",
        "cpu_execution_provider": "PASS",
        "tokenizer": "PASS",
        "model_inputs": "PASS",
        "tokenization": "PASS",
        "cpu_inference": "PASS",
        "41_class_output": "PASS",
        "label_mapping": "PASS",
    },
}

with open(RESULT_PATH, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2)

print("\n" + "=" * 70)
print("FINAL RESULT: PHASE 8 TASK 4 LOCAL CPU VERIFICATION — PASS")
print("=" * 70)
print(f"Verification JSON: {RESULT_PATH}")