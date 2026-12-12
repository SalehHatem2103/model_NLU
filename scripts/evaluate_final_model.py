#!/usr/bin/env python3
"""
Final Model Evaluation on Leakage-Free Test Set.
Evaluates trained checkpoints with comprehensive metrics.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq, torch
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             classification_report, confusion_matrix)
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import warnings
warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--exp-dir", required=True, help="Experiment directory with checkpoints")
ap.add_argument("--data-dir", default="experiments/dataset_audit/leakage_free_splits")
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--detailed", action="store_true")
ap.add_argument("--multi-seed", action="store_true")
ap.add_argument("--bootstrap", type=int, default=1000)
args = ap.parse_args()

SEEDS = [int(s) for s in args.seeds.split(",")]
EXP_DIR = Path(args.exp_dir)
DATA_DIR = Path(args.data_dir)
ORIGINAL_ROOT = Path("raw/massive_ar/ar-SA")

# Load label names from original data
meta = pq.read_schema(ORIGINAL_ROOT / "train" / "0000.parquet").metadata or {}
NAMES = json.loads(meta[b"huggingface"].decode())["info"]["features"]["intent"]["names"]
NUM_LABELS = len(NAMES)

# Load test data
test_df = pd.read_parquet(DATA_DIR / "test.parquet")
test_texts = test_df["utt"].astype(str).str.strip().tolist()
test_labels = test_df["intent"].astype(int).tolist()

# Load tokenizer
tok = AutoTokenizer.from_pretrained(EXP_DIR / "seed0" if (EXP_DIR / "seed0").exists() else "UBC-NLP/MARBERTv2")

# Find max_len from training config if available
max_len = 48
config_path = EXP_DIR / "seed0" / "config.json" if (EXP_DIR / "seed0").exists() else None
if not config_path:
    # Try parent
    config_path = EXP_DIR / "config.json"
if config_path and config_path.exists():
    with open(config_path) as f:
        cfg = json.load(f)
        max_len = cfg.get("max_position_embeddings", 48)

print(f"Evaluating {EXP_DIR} on test set ({len(test_texts)} samples)")
print(f"Max length: {max_len}")

dev = "cuda" if torch.cuda.is_available() else "cpu"
enc = lambda X: tok(X, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt")
ete = enc(test_texts)
yte = np.array(test_labels)

all_seed_results = []

for seed in SEEDS:
    seed_dir = EXP_DIR / f"seed{seed}"
    if not seed_dir.exists():
        # Try direct exp_dir
        seed_dir = EXP_DIR
        if not (seed_dir / "config.json").exists():
            print(f"WARNING: Checkpoint not found for seed {seed} at {seed_dir}")
            continue

    print(f"\n=== Seed {seed} ===")
    model = AutoModelForSequenceClassification.from_pretrained(seed_dir).to(dev)
    model.eval()

    # Get logits
    logits_list = []
    with torch.no_grad():
        for i in range(0, len(test_texts), 64):
            batch = {k: v[i:i+64].to(dev) for k, v in ete.items()}
            logits_list.append(model(**batch).logits.float().cpu().numpy())
    logits = np.concatenate(logits_list)
    preds = logits.argmax(1)

    # Metrics
    acc = accuracy_score(yte, preds)
    macro_f1 = f1_score(yte, preds, average="macro")
    weighted_f1 = f1_score(yte, preds, average="weighted")
    macro_prec = precision_score(yte, preds, average="macro", zero_division=0)
    macro_rec = recall_score(yte, preds, average="macro", zero_division=0)

    print(f"  Accuracy: {acc:.4f}")
    print(f"  Macro-F1: {macro_f1:.4f}")
    print(f"  Weighted-F1: {weighted_f1:.4f}")
    print(f"  Macro-Precision: {macro_prec:.4f}")
    print(f"  Macro-Recall: {macro_rec:.4f}")

    # Per-class metrics
    per_class_prec = precision_score(yte, preds, average=None, zero_division=0)
    per_class_rec = recall_score(yte, preds, average=None, zero_division=0)
    per_class_f1 = f1_score(yte, preds, average=None, zero_division=0)
    per_class_support = np.bincount(yte, minlength=NUM_LABELS)

    # Calendar intents
    cal_indices = {"calendar_query": 32, "calendar_set": 50, "calendar_remove": 30}
    print(f"\n  Calendar Intent F1:")
    for name, idx in cal_indices.items():
        if idx < NUM_LABELS:
            print(f"    {name}: F1={per_class_f1[idx]:.4f}, Prec={per_class_prec[idx]:.4f}, Rec={per_class_rec[idx]:.4f}, Support={per_class_support[idx]}")

    if args.detailed:
        print(f"\n  Full Classification Report:")
        print(classification_report(yte, preds, target_names=NAMES, zero_division=0, digits=4))

        print(f"\n  Confusion Matrix (top 20 confusions):")
        cm = confusion_matrix(yte, preds)
        # Find top confusions
        np.fill_diagonal(cm, 0)
        flat_idx = cm.flatten().argsort()[-20:][::-1]
        for idx in flat_idx:
            if cm.flatten()[idx] > 0:
                true_idx = idx // NUM_LABELS
                pred_idx = idx % NUM_LABELS
                print(f"    {NAMES[true_idx]} -> {NAMES[pred_idx]}: {cm[true_idx, pred_idx]}")

    # Bootstrap confidence intervals
    if args.bootstrap > 0:
        print(f"\n  Bootstrap CI ({args.bootstrap} resamples):")
        boot_acc = []
        boot_macro_f1 = []
        n = len(yte)
        for _ in range(args.bootstrap):
            idx = np.random.choice(n, n, replace=True)
            boot_acc.append(accuracy_score(yte[idx], preds[idx]))
            boot_macro_f1.append(f1_score(yte[idx], preds[idx], average="macro"))
        acc_ci = np.percentile(boot_acc, [2.5, 97.5])
        f1_ci = np.percentile(boot_macro_f1, [2.5, 97.5])
        print(f"    Accuracy: [{acc_ci[0]:.4f}, {acc_ci[1]:.4f}]")
        print(f"    Macro-F1: [{f1_ci[0]:.4f}, {f1_ci[1]:.4f}]")

    all_seed_results.append({
        "seed": seed,
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "macro_precision": float(macro_prec),
        "macro_recall": float(macro_rec),
        "per_class_f1": per_class_f1.tolist(),
        "per_class_precision": per_class_prec.tolist(),
        "per_class_recall": per_class_rec.tolist(),
        "per_class_support": per_class_support.tolist(),
    })

    del model
    if dev == "cuda":
        torch.cuda.empty_cache()

# Multi-seed summary
if args.multi_seed and len(all_seed_results) > 1:
    print(f"\n{'='*60}")
    print(f"MULTI-SEED SUMMARY ({len(all_seed_results)} seeds)")
    print(f"{'='*60}")

    for metric in ["accuracy", "macro_f1", "weighted_f1", "macro_precision", "macro_recall"]:
        vals = [r[metric] for r in all_seed_results]
        print(f"  {metric}: mean={np.mean(vals):.4f} ± {np.std(vals):.4f} (seeds: {', '.join(f'{v:.4f}' for v in vals)})")

    # Per-class multi-seed
    print(f"\n  Per-class Macro-F1 (mean ± std):")
    for i, name in enumerate(NAMES):
        vals = [r["per_class_f1"][i] for r in all_seed_results]
        mean_val = np.mean(vals)
        std_val = np.std(vals)
        support = all_seed_results[0]["per_class_support"][i]
        if support > 0:
            print(f"    {name}: {mean_val:.4f} ± {std_val:.4f} (support={support})")

print("\nDone!")