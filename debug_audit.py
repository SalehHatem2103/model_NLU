import pandas as pd
import pyarrow.parquet as pq
import json
from pathlib import Path
from collections import Counter

ROOT = Path("raw/massive_ar/ar-SA")
meta = pq.read_schema(ROOT / "train" / "0000.parquet").metadata or {}
NAMES = json.loads(meta[b"huggingface"].decode())["info"]["features"]["intent"]["names"]
data = {}
for split in ["train", "validation", "test"]:
    df = pd.read_parquet(ROOT / split / "0000.parquet")
    df["split"] = split
    df["row_id"] = range(len(df))
    data[split] = df
all_data = pd.concat([data["train"], data["validation"], data["test"]], ignore_index=True)

# Exact duplicates
exact_groups = all_data.groupby("utt").agg({
    "intent": lambda x: list(x),
    "split": lambda x: list(x),
    "row_id": lambda x: list(x)
}).reset_index()
exact_groups["n_occurrences"] = exact_groups["intent"].apply(len)
exact_groups["unique_labels"] = exact_groups["intent"].apply(lambda x: len(set(x)))
exact_groups["unique_splits"] = exact_groups["split"].apply(lambda x: len(set(x)))
exact_groups["label_conflict"] = exact_groups["unique_labels"] > 1
exact_dups = exact_groups[exact_groups["n_occurrences"] > 1].copy()

# Show some conflict examples
conflicts = exact_dups[exact_dups["label_conflict"]]
print("Label conflict examples:")
for _, row in conflicts.head(5).iterrows():
    text = row["utt"][:80]
    labels = [NAMES[int(i)] for i in row["intent"]]
    splits = row["split"]
    print(f"  Text: {text}")
    print(f"  Labels: {labels}")
    print(f"  Splits: {splits}")
    print()

# Cross-split exact overlap
cross = exact_dups[exact_dups["unique_splits"] > 1]
print(f"Cross-split groups: {len(cross)}")
for _, row in cross.head(5).iterrows():
    text = row["utt"][:80]
    labels = [NAMES[int(i)] for i in row["intent"]]
    splits = row["split"]
    print(f"  Text: {text}")
    print(f"  Labels: {labels}")
    print(f"  Splits: {splits}")
    print()