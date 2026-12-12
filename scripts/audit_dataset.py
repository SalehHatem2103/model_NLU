import pandas as pd
import pyarrow.parquet as pq
import json
from pathlib import Path
from collections import Counter

ROOT = Path("raw/massive_ar/ar-SA")
meta = pq.read_schema(ROOT / "train" / "0000.parquet").metadata or {}
NAMES = json.loads(meta[b"huggingface"].decode())["info"]["features"]["intent"]["names"]

# Load all splits
data = {}
for split in ["train", "validation", "test"]:
    df = pd.read_parquet(ROOT / split / "0000.parquet")
    data[split] = df
    print(f"{split}: {len(df)} samples, {df['utt'].nunique()} unique texts")

# 1. Exact duplicates within each split
print("\n=== EXACT DUPLICATES WITHIN SPLIT ===")
for split in ["train", "validation", "test"]:
    dup = data[split][data[split].duplicated(subset=["utt"], keep=False)]
    if len(dup) > 0:
        print(f"{split}: {len(dup)} rows involved in exact duplicates")
        for utt, group in dup.groupby("utt"):
            labels = group["intent"].unique()
            if len(labels) > 1:
                print(f"  CONFLICT: '{utt[:80]}...' -> labels: {labels} ({[NAMES[l] for l in labels]})")
            else:
                print(f"  Same label: '{utt[:80]}...' -> {NAMES[labels[0]]} x{len(group)}")
    else:
        print(f"{split}: No exact duplicates")

# 2. Cross-split exact overlap
print("\n=== CROSS-SPLIT EXACT OVERLAP ===")
train_texts = set(data["train"]["utt"])
val_texts = set(data["validation"]["utt"])
test_texts = set(data["test"]["utt"])

train_val = train_texts & val_texts
train_test = train_texts & test_texts
val_test = val_texts & test_texts

print(f"Train-Val overlap: {len(train_val)} texts")
print(f"Train-Test overlap: {len(train_test)} texts")
print(f"Val-Test overlap: {len(val_test)} texts")

# Check label agreement for overlaps
for name, overlap_set, df1, df2 in [
    ("Train-Val", train_val, data["train"], data["validation"]),
    ("Train-Test", train_test, data["train"], data["test"]),
    ("Val-Test", val_test, data["validation"], data["test"])
]:
    if overlap_set:
        conflicts = 0
        for utt in overlap_set:
            l1 = df1[df1["utt"] == utt]["intent"].values[0]
            l2 = df2[df2["utt"] == utt]["intent"].values[0]
            if l1 != l2:
                conflicts += 1
                print(f"  LABEL CONFLICT: '{utt[:80]}...' -> {NAMES[l1]} vs {NAMES[l2]}")
        print(f"  Conflicts: {conflicts}/{len(overlap_set)}")

# 3. Text length distribution
print("\n=== TEXT LENGTH DISTRIBUTION (chars) ===")
for split in ["train", "validation", "test"]:
    lengths = data[split]["utt"].str.len()
    print(f"{split}: mean={lengths.mean():.1f}, median={lengths.median():.1f}, max={lengths.max()}, min={lengths.min()}")
    print(f"  >100 chars: {(lengths > 100).sum()} ({(lengths > 100).mean():.1%})")
    print(f"  >200 chars: {(lengths > 200).sum()} ({(lengths > 200).mean():.1%})")

# 4. Token length estimate (Arabic ~4-5 chars per token)
print("\n=== ESTIMATED TOKEN LENGTH (chars/4) ===")
for split in ["train", "validation", "test"]:
    tok_est = data[split]["utt"].str.len() / 4
    for max_len in [48, 64, 96, 128]:
        pct = (tok_est > max_len).mean()
        print(f"  {split}: >{max_len} tokens: {pct:.1%}")

# 5. Class distribution details
print("\n=== CLASS DISTRIBUTION (train) ===")
train_counts = data["train"]["intent"].value_counts()
print(f"Min class: {train_counts.min()} ({NAMES[train_counts.idxmin()]})")
print(f"Max class: {train_counts.max()} ({NAMES[train_counts.idxmax()]})")
print(f"Classes with <10 samples: {(train_counts < 10).sum()}")
print(f"Classes with <20 samples: {(train_counts < 20).sum()}")
print(f"Classes with <50 samples: {(train_counts < 50).sum()}")

# 6. Missing/empty texts
print("\n=== MISSING/EMPTY TEXTS ===")
for split in ["train", "validation", "test"]:
    empty = data[split]["utt"].isna().sum()
    blank = (data[split]["utt"].str.strip() == "").sum()
    print(f"{split}: NaN={empty}, blank={blank}")

# 7. Calendar intents specifically
print("\n=== CALENDAR INTENTS DETAILS ===")
cal_intents = {"calendar_query": 32, "calendar_set": 50, "calendar_remove": 30}
for name, idx in cal_intents.items():
    for split in ["train", "validation", "test"]:
        subset = data[split][data[split]["intent"] == idx]
        print(f"  {name} ({split}): {len(subset)} samples")
        # Show first few
        for utt in subset["utt"].head(3):
            print(f"    '{utt}'")

# 8. Label mapping audit
print("\n=== LABEL MAPPING AUDIT ===")
# Current mapping
MASSIVE_MAP = {"calendar_query": "GET_APPOINTMENTS", "calendar_set": "CREATE_APPOINTMENT", "calendar_remove": "CANCEL_APPOINTMENT"}
for cal_name, sanad in MASSIVE_MAP.items():
    idx = NAMES.index(cal_name)
    print(f"  {cal_name} (idx={idx}) -> {sanad}")

# Check if any other labels might be calendar-related
calendar_keywords = ["calendar", "schedule", "appointment", "meeting", "event", "reminder"]
for i, name in enumerate(NAMES):
    if any(kw in name.lower() for kw in calendar_keywords) and name not in MASSIVE_MAP:
        print(f"  POTENTIAL CALENDAR LABEL (not mapped): {name} (idx={i})")

print("\nDone.")