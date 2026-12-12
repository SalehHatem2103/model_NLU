#!/usr/bin/env python3
"""
Verify Historical Baseline Configuration.
Inspects models/massive_marbert_e8/config.json and training logs.
"""
import json
from pathlib import Path

MODEL_DIR = Path("models/massive_marbert_e8")
OUTPUT_DIR = Path("experiments")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=== HISTORICAL BASELINE VERIFICATION ===\n")

# Check if model directory exists
if not MODEL_DIR.exists():
    print(f"ERROR: Model directory not found: {MODEL_DIR}")
    exit(1)

# Load config.json
config_path = MODEL_DIR / "config.json"
if not config_path.exists():
    print(f"ERROR: config.json not found in {MODEL_DIR}")
    exit(1)

with open(config_path, "r", encoding="utf-8") as f:
    config = json.load(f)

print("=== MODEL CONFIG (config.json) ===")
for k, v in config.items():
    print(f"  {k}: {v}")

# Check for training logs or metadata
print("\n=== CHECKING FOR TRAINING LOGS ===")
log_files = list(MODEL_DIR.glob("*.log")) + list(MODEL_DIR.glob("*log*")) + list(MODEL_DIR.glob("trainer_state.json"))
for log_file in log_files:
    print(f"Found: {log_file.name}")

# Check for any checkpoint files
checkpoints = list(MODEL_DIR.glob("pytorch_model*.bin")) + list(MODEL_DIR.glob("model*.bin")) + list(MODEL_DIR.glob("*.safetensors"))
print(f"\nCheckpoint files: {len(checkpoints)}")
for cp in checkpoints:
    print(f"  {cp.name}")

# Check config for key fields
print("\n=== KEY CONFIGURATION FIELDS ===")
key_fields = [
    "_name_or_path",
    "model_type",
    "architectures",
    "num_labels",
    "id2label",
    "label2id",
    "max_position_embeddings",
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
]

for field in key_fields:
    if field in config:
        print(f"  {field}: {config[field]}")
    else:
        print(f"  {field}: NOT FOUND")

# Check if MARBERT v1 or v2
model_name = config.get("_name_or_path", "")
print(f"\n=== MODEL IDENTIFIER ===")
print(f"  _name_or_path: {model_name}")

if "MARBERTv2" in model_name or "marbertv2" in model_name.lower():
    print("  -> MARBERTv2 detected")
elif "MARBERT" in model_name or "marbert" in model_name.lower():
    print("  -> MARBERT v1 detected")
else:
    print("  -> Unknown model type")

# Check number of labels
num_labels = config.get("num_labels", 0)
print(f"\n  num_labels: {num_labels}")

# Check id2label mapping
if "id2label" in config:
    print(f"\n=== LABEL MAPPING (id2label) ===")
    id2label = config["id2label"]
    for k, v in sorted(id2label.items(), key=lambda x: int(x[0])):
        print(f"  {k}: {v}")

# Save verification report
with open(OUTPUT_DIR / "baseline_verification.md", "w", encoding="utf-8") as f:
    f.write("# Historical Baseline Verification\n\n")
    f.write(f"**Generated:** 2026-12-08\n\n")

    f.write("## Model Configuration (config.json)\n\n")
    f.write("```json\n")
    f.write(json.dumps(config, indent=2, ensure_ascii=False))
    f.write("\n```\n\n")

    f.write("## Key Findings\n\n")
    f.write(f"- **Model identifier**: {model_name}\n")
    f.write(f"- **Model type**: {'MARBERTv2' if 'MARBERTv2' in model_name or 'marbertv2' in model_name.lower() else 'MARBERT v1' if 'MARBERT' in model_name or 'marbert' in model_name.lower() else 'Unknown'}\n")
    f.write(f"- **Number of labels**: {num_labels}\n")
    f.write(f"- **Max position embeddings**: {config.get('max_position_embeddings', 'NOT FOUND')}\n")
    f.write(f"- **Hidden size**: {config.get('hidden_size', 'NOT FOUND')}\n")
    f.write(f"- **Num hidden layers**: {config.get('num_hidden_layers', 'NOT FOUND')}\n")
    f.write(f"- **Num attention heads**: {config.get('num_attention_heads', 'NOT FOUND')}\n")

    f.write("\n## Label Mapping (id2label)\n\n")
    if "id2label" in config:
        f.write("| Index | Label |\n")
        f.write("|-------|-------|\n")
        for k, v in sorted(config["id2label"].items(), key=lambda x: int(x[0])):
            f.write(f"| {k} | {v} |\n")
    else:
        f.write("NOT FOUND in config\n")

    f.write("\n## Training Configuration (from logs/metadata)\n\n")
    f.write("**Need to inspect training logs for:**\n")
    f.write("- Epochs trained\n")
    f.write("- Learning rate\n")
    f.write("- Batch size\n")
    f.write("- Weight decay\n")
    f.write("- Scheduler\n")
    f.write("- Max sequence length\n")
    f.write("- Training split used\n")
    f.write("- Evaluation split used\n\n")

    if log_files:
        f.write("Found log files:\n")
        for lf in log_files:
            f.write(f"- {lf.name}\n")
    else:
        f.write("No training logs found in model directory.\n")

    f.write("\n## Reported Historical Performance\n\n")
    f.write("- **Accuracy**: 83.2%\n")
    f.write("- **Macro-F1**: 79.7%\n")
    f.write("- **Epochs**: 8 (reported)\n")
    f.write("- **Model**: MARBERT (v1 or v2 to be confirmed)\n\n")

    f.write("## Next Steps\n\n")
    f.write("1. Confirm model is MARBERTv2 (UBC-NLP/MARBERTv2) or MARBERT v1\n")
    f.write("2. Extract training hyperparameters from logs if available\n")
    f.write("3. Use verified config for Experiment A (reproduced baseline)\n")
    f.write("4. If logs unavailable, use reasonable defaults documented here\n")

print("\nReport saved to experiments/baseline_verification.md")
print("Done!")