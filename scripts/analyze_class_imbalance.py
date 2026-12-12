#!/usr/bin/env python3
"""
Class Imbalance Analysis for MASSIVE Arabic dataset.
Analyzes training support and validation performance per class.
Investigates class weighting strategies.
"""
import pandas as pd
import pyarrow.parquet as pq
import json
import numpy as np
from pathlib import Path
from collections import Counter

ROOT = Path("raw/massive_ar/ar-SA")
OUTPUT_DIR = Path("experiments/class_imbalance")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load label names
meta = pq.read_schema(ROOT / "train" / "0000.parquet").metadata or {}
NAMES = json.loads(meta[b"huggingface"].decode())["info"]["features"]["intent"]["names"]

# Load leakage-free splits if available
leakage_free_dir = Path("experiments/dataset_audit/leakage_free_splits")
if leakage_free_dir.exists():
    print("Using leakage-free splits...")
    train_df = pd.read_parquet(leakage_free_dir / "train.parquet")
    val_df = pd.read_parquet(leakage_free_dir / "validation.parquet")
    test_df = pd.read_parquet(leakage_free_dir / "test.parquet")
else:
    print("Using original splits...")
    train_df = pd.read_parquet(ROOT / "train" / "0000.parquet")
    val_df = pd.read_parquet(ROOT / "validation" / "0000.parquet")
    test_df = pd.read_parquet(ROOT / "test" / "0000.parquet")

print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

# ============================================================
# CLASS DISTRIBUTION ANALYSIS
# ============================================================
print("\n=== CLASS DISTRIBUTION ===")
train_dist = train_df["intent"].value_counts().sort_index()
val_dist = val_df["intent"].value_counts().sort_index()
test_dist = test_df["intent"].value_counts().sort_index()

stats = []
for i, name in enumerate(NAMES):
    t = train_dist.get(i, 0)
    v = val_dist.get(i, 0)
    te = test_dist.get(i, 0)
    stats.append({
        "intent": name,
        "train": int(t),
        "val": int(v),
        "test": int(te),
        "total": int(t + v + te),
    })

stats_df = pd.DataFrame(stats)
stats_df.to_csv(OUTPUT_DIR / "class_distribution.csv", index=False)
print(f"Saved class_distribution.csv")

# Summary statistics
print(f"\nTrain: {len(train_df)} samples, {len(train_dist)} classes")
print(f"  Min class size: {train_dist.min()} ({NAMES[train_dist.idxmin()]})")
print(f"  Max class size: {train_dist.max()} ({NAMES[train_dist.idxmax()]})")
print(f"  Mean: {train_dist.mean():.1f}")
print(f"  Median: {train_dist.median():.1f}")
print(f"  Classes < 10: {(train_dist < 10).sum()}")
print(f"  Classes < 20: {(train_dist < 20).sum()}")
print(f"  Classes < 50: {(train_dist < 50).sum()}")

print(f"\nVal: {len(val_df)} samples, {len(val_dist)} classes")
print(f"  Min class size: {val_dist.min()} ({NAMES[val_dist.idxmin()]})")
print(f"  Max class size: {val_dist.max()} ({NAMES[val_dist.idxmax()]})")
print(f"  Classes < 10: {(val_dist < 10).sum()}")

print(f"\nTest: {len(test_df)} samples, {len(test_dist)} classes")
print(f"  Min class size: {test_dist.min()} ({NAMES[test_dist.idxmin()]})")
print(f"  Max class size: {test_dist.max()} ({NAMES[test_dist.idxmax()]})")
print(f"  Classes < 10: {(test_dist < 10).sum()}")

# ============================================================
# CLASS WEIGHTING STRATEGIES
# ============================================================
print("\n=== CLASS WEIGHTING STRATEGIES ===")

# Get training counts as array
train_counts = np.array([train_dist.get(i, 0) for i in range(60)], dtype=float)

# Strategy 1: Inverse frequency
inv_freq = 1.0 / np.maximum(train_counts, 1)
inv_freq_norm = inv_freq / inv_freq.sum() * 60  # normalize to sum to num_classes
print(f"\nInverse Frequency (normalized):")
print(f"  Min weight: {inv_freq_norm.min():.4f} ({NAMES[inv_freq_norm.argmin()]})")
print(f"  Max weight: {inv_freq_norm.max():.4f} ({NAMES[inv_freq_norm.argmax()]})")

# Strategy 2: Inverse square root
inv_sqrt = 1.0 / np.sqrt(np.maximum(train_counts, 1))
inv_sqrt_norm = inv_sqrt / inv_sqrt.sum() * 60
print(f"\nInverse Square Root (normalized):")
print(f"  Min weight: {inv_sqrt_norm.min():.4f} ({NAMES[inv_sqrt_norm.argmin()]})")
print(f"  Max weight: {inv_sqrt_norm.max():.4f} ({NAMES[inv_sqrt_norm.argmax()]})")

# Strategy 3: Effective number of samples (CB loss)
beta = 0.9999
effective_num = (1 - beta ** train_counts) / (1 - beta)
cb_weights = 1.0 / effective_num
cb_weights_norm = cb_weights / cb_weights.sum() * 60
print(f"\nClass-Balanced (beta=0.9999) (normalized):")
print(f"  Min weight: {cb_weights_norm.min():.4f} ({NAMES[cb_weights_norm.argmin()]})")
print(f"  Max weight: {cb_weights_norm.max():.4f} ({NAMES[cb_weights_norm.argmax()]})")

# Strategy 4: Focal loss gamma values to consider
print(f"\nFocal Loss gamma values to evaluate: 1.0, 2.0")
print(f"  (Applied on top of CE loss, reduces weight of easy examples)")

# ============================================================
# CALENDAR INTENTS SPECIFIC
# ============================================================
print("\n=== CALENDAR INTENTS (Primary Targets) ===")
cal_intents = {"calendar_query": 32, "calendar_set": 50, "calendar_remove": 30}
for name, idx in cal_intents.items():
    t = train_counts[idx]
    v = val_dist.get(idx, 0)
    te = test_dist.get(idx, 0)
    w_inv = inv_freq_norm[idx]
    w_sqrt = inv_sqrt_norm[idx]
    w_cb = cb_weights_norm[idx]
    print(f"  {name}: train={int(t)}, val={int(v)}, test={int(te)}")
    print(f"    inv_freq_weight={w_inv:.4f}, inv_sqrt_weight={w_sqrt:.4f}, cb_weight={w_cb:.4f}")

# ============================================================
# RECOMMENDATION
# ============================================================
print("\n=== RECOMMENDATION ===")
print(f"Class imbalance ratio (max/min): {train_dist.max() / train_dist.min():.1f}x")
print(f"Majority class (calendar_set): {train_dist.max()} samples")
print(f"Minority class ({NAMES[train_dist.idxmin()]}): {train_dist.min()} samples")

# Check if imbalance is severe enough to warrant weighting
if train_dist.max() / train_dist.min() > 100:
    print("\nSEVERE imbalance detected (>100x). Recommendations:")
    print("  1. Inverse-frequency class weights (primary)")
    print("  2. Inverse-square-root (less aggressive)")
    print("  3. Focal loss with gamma=2 (handles hard examples)")
    print("  4. Combine: class weights + focal loss")
elif train_dist.max() / train_dist.min() > 20:
    print("\nMODERATE imbalance detected (>20x). Recommendations:")
    print("  1. Inverse-square-root class weights (primary)")
    print("  2. Focal loss with gamma=1-2")
    print("  3. Test both with and without weighting")
else:
    print("\nMILD imbalance. Standard training may suffice.")
    print("  Test weighting as ablation only.")

# ============================================================
# SAVE DETAILED REPORT
# ============================================================
with open(OUTPUT_DIR / "strategy.md", "w", encoding="utf-8") as f:
    f.write("# Class Imbalance Analysis & Weighting Strategy\n\n")
    f.write(f"**Generated:** 2026-12-08\n\n")

    f.write("## Class Distribution (Leakage-Free Splits)\n\n")
    f.write(f"- Train: {len(train_df)} samples, {len(train_dist)} classes\n")
    f.write(f"- Validation: {len(val_df)} samples, {len(val_dist)} classes\n")
    f.write(f"- Test: {len(test_df)} samples, {len(test_dist)} classes\n\n")

    f.write("### Train Distribution\n\n")
    f.write(f"- Mean: {train_dist.mean():.1f}\n")
    f.write(f"- Median: {train_dist.median():.1f}\n")
    f.write(f"- Min: {train_dist.min()} ({NAMES[train_dist.idxmin()]})\n")
    f.write(f"- Max: {train_dist.max()} ({NAMES[train_dist.idxmax()]})\n")
    f.write(f"- Imbalance ratio (max/min): {train_dist.max() / train_dist.min():.1f}x\n")
    f.write(f"- Classes < 10: {(train_dist < 10).sum()}\n")
    f.write(f"- Classes < 20: {(train_dist < 20).sum()}\n")
    f.write(f"- Classes < 50: {(train_dist < 50).sum()}\n\n")

    f.write("### Validation Distribution\n\n")
    f.write(f"- Min: {val_dist.min()} ({NAMES[val_dist.idxmin()]})\n")
    f.write(f"- Max: {val_dist.max()} ({NAMES[val_dist.idxmax()]})\n")
    f.write(f"- Classes < 10: {(val_dist < 10).sum()}\n\n")

    f.write("### Test Distribution\n\n")
    f.write(f"- Min: {test_dist.min()} ({NAMES[test_dist.idxmin()]})\n")
    f.write(f"- Max: {test_dist.max()} ({NAMES[test_dist.idxmax()]})\n")
    f.write(f"- Classes < 10: {(test_dist < 10).sum()}\n\n")

    f.write("## Full Class Distribution Table\n\n")
    f.write("| Intent | Train | Val | Test | Total |\n")
    f.write("|--------|-------|-----|------|-------|\n")
    for s in stats:
        f.write(f"| {s['intent']} | {s['train']} | {s['val']} | {s['test']} | {s['total']} |\n")

    f.write("\n## Weighting Strategies\n\n")

    f.write("### 1. Inverse Frequency (Normalized)\n\n")
    f.write("```python\nweights = 1.0 / train_counts\nweights = weights / weights.sum() * num_classes\n```\n\n")
    f.write("| Intent | Train Count | Weight |\n")
    f.write("|--------|-------------|--------|\n")
    for i, name in enumerate(NAMES):
        f.write(f"| {name} | {int(train_counts[i])} | {inv_freq_norm[i]:.4f} |\n")

    f.write("\n### 2. Inverse Square Root (Normalized)\n\n")
    f.write("```python\nweights = 1.0 / sqrt(train_counts)\nweights = weights / weights.sum() * num_classes\n```\n\n")
    f.write("| Intent | Train Count | Weight |\n")
    f.write("|--------|-------------|--------|\n")
    for i, name in enumerate(NAMES):
        f.write(f"| {name} | {int(train_counts[i])} | {inv_sqrt_norm[i]:.4f} |\n")

    f.write("\n### 3. Class-Balanced Loss (CB Loss, beta=0.9999)\n\n")
    f.write("```python\neffective_num = (1 - beta^n) / (1 - beta)\nweights = 1.0 / effective_num\nweights = weights / weights.sum() * num_classes\n```\n\n")
    f.write("| Intent | Train Count | Weight |\n")
    f.write("|--------|-------------|--------|\n")
    for i, name in enumerate(NAMES):
        f.write(f"| {name} | {int(train_counts[i])} | {cb_weights_norm[i]:.4f} |\n")

    f.write("\n## Calendar Intents (Primary Targets)\n\n")
    f.write("| Intent | Train | Val | Test | inv_freq | inv_sqrt | cb_loss |\n")
    f.write("|--------|-------|-----|------|----------|----------|---------|\n")
    for name, idx in cal_intents.items():
        f.write(f"| {name} | {int(train_counts[idx])} | {val_dist.get(idx, 0)} | {test_dist.get(idx, 0)} | {inv_freq_norm[idx]:.4f} | {inv_sqrt_norm[idx]:.4f} | {cb_weights_norm[idx]:.4f} |\n")

    f.write("\n## Focal Loss\n\n")
    f.write("```python\n# Focal Loss: FL = -alpha * (1 - pt)^gamma * log(pt)\n# gamma=1: moderate focus on hard examples\n# gamma=2: strong focus on hard examples\n# Can combine with class weights (alpha)\n```\n\n")
    f.write("Recommended gamma values to test: 1.0, 2.0\n\n")

    f.write("## Recommendations\n\n")
    if train_dist.max() / train_dist.min() > 100:
        f.write("**SEVERE imbalance detected (>100x).**\n\n")
        f.write("**Primary strategy:** Inverse-frequency class weights + Focal loss (gamma=2)\n\n")
        f.write("**Experiments to run:**\n")
        f.write("1. Baseline: No weighting\n")
        f.write("2. Inv-freq weights only\n")
        f.write("3. Inv-sqrt weights only\n")
        f.write("4. Focal loss gamma=1 (no class weights)\n")
        f.write("5. Focal loss gamma=2 (no class weights)\n")
        f.write("6. Inv-freq weights + Focal gamma=2\n")
        f.write("7. Inv-sqrt weights + Focal gamma=2\n\n")
        f.write("**Decision criterion:** Validation Macro-F1 improvement without unacceptable regression in majority classes (calendar_set, play_music, general_quirky, qa_factoid, news_query, weather_query).\n\n")
    elif train_dist.max() / train_dist.min() > 20:
        f.write("**MODERATE imbalance detected (>20x).**\n\n")
        f.write("**Primary strategy:** Inverse-square-root class weights\n\n")
        f.write("**Experiments to run:**\n")
        f.write("1. Baseline: No weighting\n")
        f.write("2. Inv-sqrt weights\n")
        f.write("3. Focal loss gamma=1\n")
        f.write("4. Focal loss gamma=2\n")
        f.write("5. Inv-sqrt + Focal gamma=1\n\n")
    else:
        f.write("**MILD imbalance.** Standard training likely sufficient.\n\n")
        f.write("**Experiments to run:**\n")
        f.write("1. Baseline: No weighting\n")
        f.write("2. Inv-sqrt weights (ablation)\n")
        f.write("3. Focal loss gamma=1 (ablation)\n\n")

    f.write("## Validation Metric for Selection\n\n")
    f.write("**Validation Macro-F1** is the primary selection metric.\n")
    f.write("Per-class F1 for calendar intents must be monitored:\n")
    f.write("- calendar_query (GET_APPOINTMENTS)\n")
    f.write("- calendar_set (CREATE_APPOINTMENT)\n")
    f.write("- calendar_remove (CANCEL_APPOINTMENT)\n\n")

    f.write("## Implementation Notes\n\n")
    f.write("- Apply weights in loss function: `CrossEntropyLoss(weight=class_weights)`\n")
    f.write("- For focal loss, implement custom loss or use `torch.nn.functional.cross_entropy` with per-sample weights\n")
    f.write("- Log per-class validation F1 for every experiment\n")
    f.write("- Do NOT use test set for weighting decisions\n")

print(f"\nReport saved to {OUTPUT_DIR / 'strategy.md'}")
print("Done!")