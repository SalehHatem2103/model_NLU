#!/usr/bin/env python3
"""
Token length analysis using actual MARBERTv2 tokenizer on ALL utterances.
Reports token-length distribution and truncation rates at various max_lengths.
"""
import pandas as pd
import pyarrow.parquet as pq
import json
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer
import warnings
warnings.filterwarnings("ignore")

ROOT = Path("raw/massive_ar/ar-SA")
OUTPUT_DIR = Path("experiments/token_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load label names
meta = pq.read_schema(ROOT / "train" / "0000.parquet").metadata or {}
NAMES = json.loads(meta[b"huggingface"].decode())["info"]["features"]["intent"]["names"]

# Load all splits (use leakage-free splits if available, otherwise original)
leakage_free_dir = Path("experiments/dataset_audit/leakage_free_splits")
if leakage_free_dir.exists():
    print("Using leakage-free splits for token analysis...")
    train_df = pd.read_parquet(leakage_free_dir / "train.parquet")
    val_df = pd.read_parquet(leakage_free_dir / "validation.parquet")
    test_df = pd.read_parquet(leakage_free_dir / "test.parquet")
else:
    print("Using original splits for token analysis...")
    train_df = pd.read_parquet(ROOT / "train" / "0000.parquet")
    val_df = pd.read_parquet(ROOT / "validation" / "0000.parquet")
    test_df = pd.read_parquet(ROOT / "test" / "0000.parquet")

all_data = pd.concat([train_df, val_df, test_df], ignore_index=True)
print(f"Total samples: {len(all_data)} (train={len(train_df)}, val={len(val_df)}, test={len(test_df)})")

# Load MARBERTv2 tokenizer
print("Loading MARBERTv2 tokenizer...")
tokenizer = AutoTokenizer.from_pretrained("UBC-NLP/MARBERTv2")

# Tokenize all utterances
print("Tokenizing all utterances...")
token_lengths = []
batch_size = 1000
for i in range(0, len(all_data), batch_size):
    batch_texts = all_data["utt"].iloc[i:i+batch_size].tolist()
    # Tokenize without padding/truncation to get actual lengths
    encoded = tokenizer(batch_texts, add_special_tokens=True, padding=False, truncation=False)
    lengths = [len(ids) for ids in encoded["input_ids"]]
    token_lengths.extend(lengths)
    if i % 5000 == 0:
        print(f"  Processed {i}/{len(all_data)}")

token_lengths = np.array(token_lengths)
print(f"Tokenization complete. Shape: {token_lengths.shape}")

# Split token lengths by split
train_tokens = token_lengths[:len(train_df)]
val_tokens = token_lengths[len(train_df):len(train_df)+len(val_df)]
test_tokens = token_lengths[len(train_df)+len(val_df):]

# ============================================================
# STATISTICS
# ============================================================
print("\n=== TOKEN LENGTH STATISTICS ===")
for name, tokens in [("Train", train_tokens), ("Val", val_tokens), ("Test", test_tokens), ("All", token_lengths)]:
    print(f"\n{name} ({len(tokens)} samples):")
    print(f"  Mean: {tokens.mean():.1f}")
    print(f"  Median: {np.median(tokens):.1f}")
    print(f"  Std: {tokens.std():.1f}")
    print(f"  Min: {tokens.min()}")
    print(f"  Max: {tokens.max()}")
    for p in [50, 75, 90, 95, 99, 99.9]:
        print(f"  P{p}: {np.percentile(tokens, p):.1f}")

# Truncation rates at various max_lengths
print("\n=== TRUNCATION RATES ===")
max_lengths = [48, 64, 96, 128, 160, 192, 256]
for max_len in max_lengths:
    train_trunc = (train_tokens > max_len).mean()
    val_trunc = (val_tokens > max_len).mean()
    test_trunc = (test_tokens > max_len).mean()
    all_trunc = (token_lengths > max_len).mean()
    print(f"  max_len={max_len}: train={train_trunc:.2%}, val={val_trunc:.2%}, test={test_trunc:.2%}, all={all_trunc:.2%}")

# Per-intent token length analysis
print("\n=== PER-INTENT TOKEN LENGTHS (Train) ===")
intent_token_stats = []
for intent_idx in range(60):
    mask = train_df["intent"] == intent_idx
    if mask.sum() > 0:
        intent_tokens = train_tokens[mask.values]
        intent_token_stats.append({
            "intent": int(intent_idx),
            "intent_name": NAMES[intent_idx],
            "count": int(mask.sum()),
            "mean": float(intent_tokens.mean()),
            "median": float(np.median(intent_tokens)),
            "max": int(intent_tokens.max()),
            "p95": float(np.percentile(intent_tokens, 95)),
            "trunc_48": float((intent_tokens > 48).mean()),
            "trunc_64": float((intent_tokens > 64).mean()),
            "trunc_96": float((intent_tokens > 96).mean()),
            "trunc_128": float((intent_tokens > 128).mean()),
        })

# Sort by mean token length
intent_token_stats.sort(key=lambda x: x["mean"], reverse=True)

print("Top 10 longest intents (by mean token length):")
for s in intent_token_stats[:10]:
    print(f"  {s['intent_name']}: mean={s['mean']:.1f}, max={s['max']}, trunc@48={s['trunc_48']:.1%}")

print("\nTop 10 shortest intents (by mean token length):")
for s in intent_token_stats[-10:]:
    print(f"  {s['intent_name']}: mean={s['mean']:.1f}, max={s['max']}, trunc@48={s['trunc_48']:.1%}")

# Calendar intents specifically
print("\n=== CALENDAR INTENTS TOKEN LENGTHS ===")
cal_intents = {"calendar_query": 32, "calendar_set": 50, "calendar_remove": 30}
for name, idx in cal_intents.items():
    s = next(x for x in intent_token_stats if x["intent"] == idx)
    print(f"  {name}: mean={s['mean']:.1f}, median={s['median']:.1f}, max={s['max']}, p95={s['p95']:.1f}")
    print(f"    trunc@48={s['trunc_48']:.1%}, trunc@64={s['trunc_64']:.1%}, trunc@96={s['trunc_96']:.1%}")

# ============================================================
# RECOMMENDATION
# ============================================================
print("\n=== RECOMMENDATION ===")
# Based on train/val only (not test)
train_val_tokens = np.concatenate([train_tokens, val_tokens])
for max_len in [48, 64, 96, 128]:
    trunc = (train_val_tokens > max_len).mean()
    print(f"  max_len={max_len}: train+val truncation rate = {trunc:.2%}")

# Recommended max_length: smallest where truncation < 1% on train+val
for max_len in [48, 64, 96, 128, 160, 192]:
    trunc = (train_val_tokens > max_len).mean()
    if trunc < 0.01:
        print(f"\n  RECOMMENDED max_length: {max_len} (truncation {trunc:.2%} on train+val)")
        break
else:
    print(f"\n  RECOMMENDED max_length: 192 (truncation {(train_val_tokens > 192).mean():.2%} on train+val)")

# ============================================================
# SAVE REPORT
# ============================================================
print("\n=== SAVING REPORT ===")

with open(OUTPUT_DIR / "token_length_report.md", "w", encoding="utf-8") as f:
    f.write("# Token Length Analysis Report (MARBERTv2 Tokenizer)\n\n")
    f.write(f"**Generated:** 2026-12-08\n\n")
    f.write(f"**Total samples analyzed:** {len(all_data)} (train={len(train_df)}, val={len(val_df)}, test={len(test_df)})\n\n")

    f.write("## Overall Statistics\n\n")
    for name, tokens in [("Train", train_tokens), ("Validation", val_tokens), ("Test", test_tokens), ("All", token_lengths)]:
        f.write(f"### {name} ({len(tokens)} samples)\n")
        f.write(f"- Mean: {tokens.mean():.1f}\n")
        f.write(f"- Median: {np.median(tokens):.1f}\n")
        f.write(f"- Std: {tokens.std():.1f}\n")
        f.write(f"- Min: {tokens.min()}\n")
        f.write(f"- Max: {tokens.max()}\n")
        for p in [50, 75, 90, 95, 99, 99.9]:
            f.write(f"- P{p}: {np.percentile(tokens, p):.1f}\n")
        f.write("\n")

    f.write("## Truncation Rates\n\n")
    f.write("| max_length | Train | Val | Test | All |\n")
    f.write("|------------|-------|-----|------|-----|\n")
    for max_len in [48, 64, 96, 128, 160, 192, 256]:
        train_trunc = (train_tokens > max_len).mean()
        val_trunc = (val_tokens > max_len).mean()
        test_trunc = (test_tokens > max_len).mean()
        all_trunc = (token_lengths > max_len).mean()
        f.write(f"| {max_len} | {train_trunc:.2%} | {val_trunc:.2%} | {test_trunc:.2%} | {all_trunc:.2%} |\n")
    f.write("\n")

    f.write("## Per-Intent Token Lengths (Train)\n\n")
    f.write("| Intent | Count | Mean | Median | Max | P95 | Trunc@48 | Trunc@64 | Trunc@96 | Trunc@128 |\n")
    f.write("|--------|-------|------|--------|-----|-----|----------|----------|----------|-----------|\n")
    for s in intent_token_stats:
        f.write(f"| {s['intent_name']} | {s['count']} | {s['mean']:.1f} | {s['median']:.1f} | {s['max']} | {s['p95']:.1f} | {s['trunc_48']:.1%} | {s['trunc_64']:.1%} | {s['trunc_96']:.1%} | {s['trunc_128']:.1%} |\n")
    f.write("\n")

    f.write("## Calendar Intents Detail\n\n")
    for name, idx in cal_intents.items():
        s = next(x for x in intent_token_stats if x["intent"] == idx)
        f.write(f"### {name}\n")
        f.write(f"- Mean: {s['mean']:.1f}\n")
        f.write(f"- Median: {s['median']:.1f}\n")
        f.write(f"- Max: {s['max']}\n")
        f.write(f"- P95: {s['p95']:.1f}\n")
        f.write(f"- Truncation @ 48: {s['trunc_48']:.1%}\n")
        f.write(f"- Truncation @ 64: {s['trunc_64']:.1%}\n")
        f.write(f"- Truncation @ 96: {s['trunc_96']:.1%}\n")
        f.write(f"- Truncation @ 128: {s['trunc_128']:.1%}\n\n")

    f.write("## Recommendation\n\n")
    f.write("Based on **train+val only** (test not used for hyperparameter selection):\n\n")
    for max_len in [48, 64, 96, 128, 160, 192]:
        trunc = (train_val_tokens > max_len).mean()
        f.write(f"- max_length={max_len}: truncation rate = {trunc:.2%}\n")

    # Find recommended
    for max_len in [48, 64, 96, 128, 160, 192]:
        trunc = (train_val_tokens > max_len).mean()
        if trunc < 0.01:
            f.write(f"\n**RECOMMENDED max_length: {max_len}** (truncation {trunc:.2%} on train+val)\n")
            f.write("\n*Rationale: Keep truncation below 1% on train+val data. Test data was not used for this decision.*\n")
            break
    else:
        f.write(f"\n**RECOMMENDED max_length: 192** (truncation {(train_val_tokens > 192).mean():.2%} on train+val)\n")

    f.write("\n## Notes\n\n")
    f.write("- Analysis uses actual MARBERTv2 tokenizer (UBC-NLP/MARBERTv2)\n")
    f.write("- Special tokens (CLS, SEP) included in counts\n")
    f.write("- Truncation rates computed on train+val only; test set kept isolated\n")
    f.write("- If using leakage-free splits, statistics reflect new split distribution\n")

print("Done! Report saved to:", OUTPUT_DIR / "token_length_report.md")