
# ============================================================
# SANAD - ARBERTv2 Local Testing
# Model: ARBERTv2 Fine-tuned with Inverse Frequency (C)
# ============================================================

import os

# IMPORTANT: Must be set BEFORE importing transformers
os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

MODEL_PATH = Path(
    r"E:\code\python\sanad_ai\models\ARBERTv2_C_inv_freq"
)

DEVICE = torch.device("cpu")

MAX_LENGTH = 48
TOP_K = 5


# ------------------------------------------------------------
# 2. Environment
# ------------------------------------------------------------

torch.set_num_threads(4)

print("=" * 55, flush=True)
print("SANAD - ARBERTv2 Model Testing", flush=True)
print("=" * 55, flush=True)

print("\n[1] Checking environment...", flush=True)
print("PyTorch:", torch.__version__, flush=True)
print("Device:", DEVICE, flush=True)
print("Async loading:", os.environ["HF_DEACTIVATE_ASYNC_LOAD"])


# ------------------------------------------------------------
# 3. Check model files
# ------------------------------------------------------------

print("\n[2] Checking model files...", flush=True)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model directory not found: {MODEL_PATH}"
    )

required_files = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors"
]

for filename in required_files:
    file_path = MODEL_PATH / filename

    exists = file_path.exists()

    print(f"{filename}: {exists}", flush=True)

    if not exists:
        raise FileNotFoundError(
            f"Missing model file: {file_path}"
        )


# ------------------------------------------------------------
# 4. Load tokenizer
# ------------------------------------------------------------

print("\n[3] Loading tokenizer...", flush=True)

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True
)

print("Tokenizer loaded successfully!", flush=True)


# ------------------------------------------------------------
# 5. Load model
# ------------------------------------------------------------

print("\n[4] Loading model sequentially on CPU...", flush=True)

model = AutoModelForSequenceClassification.from_pretrained(
    str(MODEL_PATH),
    local_files_only=True,
    use_safetensors=True,
    dtype=torch.float32,
    low_cpu_mem_usage=False
)

model.to(DEVICE)
model.eval()

print("Model loaded successfully!", flush=True)


# ------------------------------------------------------------
# 6. Model information
# ------------------------------------------------------------

print("\n[5] Model information", flush=True)

print("Architecture:", model.config.model_type, flush=True)
print("Number of labels:", model.config.num_labels, flush=True)
print("Hidden size:", model.config.hidden_size, flush=True)
print("Device:", next(model.parameters()).device, flush=True)

id2label = {
    int(key): value
    for key, value in model.config.id2label.items()
}


# ------------------------------------------------------------
# 7. Prediction function
# ------------------------------------------------------------

def predict_intent(text, top_k=TOP_K):

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input text must not be empty.")

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        outputs = model(**inputs)

    probabilities = torch.softmax(
        outputs.logits,
        dim=-1
    )

    k = min(top_k, model.config.num_labels)

    top_probs, top_ids = torch.topk(
        probabilities,
        k=k,
        dim=-1
    )

    results = []

    for prob, idx in zip(
        top_probs[0],
        top_ids[0]
    ):

        label_id = idx.item()

        label = id2label.get(
            label_id,
            f"LABEL_{label_id}"
        )

        confidence = prob.item()

        results.append({
            "intent_id": label_id,
            "intent": label,
            "confidence": confidence
        })

    print("\n" + "=" * 55)
    print("INPUT:", text)
    print("=" * 55)

    for rank, result in enumerate(results, start=1):

        print(
            f"{rank}. {result['intent']:<30}"
            f" | {result['confidence']:.4f}"
        )

    print(
        "\nPredicted Intent:",
        results[0]["intent"]
    )

    print(
        "Confidence:",
        f"{results[0]['confidence']:.4%}"
    )

    return results


# ------------------------------------------------------------
# 8. Interactive testing
# ------------------------------------------------------------

if __name__ == "__main__":

    print("\n[6] Running initial prediction...", flush=True)

    predict_intent("عايز أعرف مواعيد أدويتي")

    print("\n" + "=" * 55)
    print("Interactive Testing")
    print("Type 'exit' to stop.")
    print("=" * 55)

    while True:

        try:
            user_text = input("\nEnter Arabic text: ").strip()

            if user_text.lower() in ["exit", "quit"]:
                print("Testing stopped.")
                break

            if not user_text:
                continue

            predict_intent(user_text)

        except KeyboardInterrupt:
            print("\nTesting stopped.")
            break

        except Exception as error:
            print("Prediction error:", error)
