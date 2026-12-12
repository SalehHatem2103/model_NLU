#!/usr/bin/env python3
"""
Create leakage-free experimental splits using conservative grouping.
Groups exact duplicates together and assigns entire clusters to single splits.
Uses stratified group splitting to preserve class balance.
"""
import pandas as pd
import pyarrow.parquet as pq
import json
import numpy as np
from pathlib import Path
from collections import defaultdict, Counter
from sklearn.model_selection import StratifiedGroupKFold
import warnings
warnings.filterwarnings("ignore")

ROOT = Path("raw/massive_ar/ar-SA")
OUTPUT_DIR = Path("experiments/dataset_audit")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load label names
meta = pq.read_schema(ROOT / "train" / "0000.parquet").metadata or {}
NAMES = json.loads(meta[b"huggingface"].decode())["info"]["features"]["intent"]["names"]

# Load all splits
data = {}
for split in ["train", "validation", "test"]:
    df = pd.read_parquet(ROOT / split / "0000.parquet")
    df["original_split"] = split
    df["original_row_id"] = range(len(df))
    data[split] = df

all_data = pd.concat([data["train"], data["validation"], data["test"]], ignore_index=True)
print(f"Total samples: {len(all_data)}")

# ============================================================
# 1. BUILD EXACT DUPLICATE CLUSTERS
# ============================================================
print("\n=== BUILDING EXACT DUPLICATE CLUSTERS ===")
# Add global index as a column
all_data = all_data.reset_index(drop=True)
all_data["global_idx"] = all_data.index

exact_groups = all_data.groupby("utt").agg({
    "intent": lambda x: list(x),
    "original_split": lambda x: list(x),
    "original_row_id": lambda x: list(x),
    "global_idx": lambda x: list(x)  # global index in all_data
}).reset_index()

exact_groups["n_occurrences"] = exact_groups["intent"].apply(len)
exact_groups["unique_labels"] = exact_groups["intent"].apply(lambda x: len(set(x)))
exact_groups["unique_splits"] = exact_groups["original_split"].apply(lambda x: len(set(x)))
exact_groups["label_conflict"] = exact_groups["unique_labels"] > 1

# Only keep duplicates (n > 1)
exact_dups = exact_groups[exact_groups["n_occurrences"] > 1].copy()
print(f"Exact duplicate groups: {len(exact_dups)}")

# Assign cluster IDs
exact_dups["cluster_id"] = range(len(exact_dups))

# Map each global index to its cluster ID
index_to_cluster = {}
for _, row in exact_dups.iterrows():
    for idx in row["global_idx"]:
        index_to_cluster[idx] = row["cluster_id"]

# Assign cluster IDs to all data (singletons get unique negative IDs)
all_data["cluster_id"] = all_data.index.map(lambda x: index_to_cluster.get(x, -1 - x))

# Verify cluster assignments
cluster_counts = all_data["cluster_id"].value_counts()
print(f"Total clusters: {len(cluster_counts)}")
print(f"  Multi-sample clusters: {(cluster_counts > 1).sum()}")
print(f"  Singleton clusters: {(cluster_counts == 1).sum()}")

# Check cluster purity (all same intent?)
impure_clusters = 0
for cid, group in all_data.groupby("cluster_id"):
    if len(group) > 1:
        intents = group["intent"].unique()
        if len(intents) > 1:
            impure_clusters += 1
print(f"Impure clusters (multiple intents): {impure_clusters}")

# ============================================================
# 2. STRATIFIED GROUP SPLIT
# ============================================================
print("\n=== CREATING LEAKAGE-FREE SPLITS ===")

# We need to assign each cluster to train/val/test
# Use the majority intent of each cluster for stratification
cluster_info = []
for cid, group in all_data.groupby("cluster_id"):
    # Majority intent
    intent_counts = group["intent"].value_counts()
    majority_intent = intent_counts.index[0]
    cluster_size = len(group)
    cluster_info.append({
        "cluster_id": cid,
        "majority_intent": majority_intent,
        "size": cluster_size,
        "indices": group.index.tolist()
    })

cluster_df = pd.DataFrame(cluster_info)
print(f"Clusters to assign: {len(cluster_df)}")

# Stratified split on cluster level
# Target: roughly 70% train, 15% val, 15% test (similar to original proportions)
# Original: train=11514, val=2033, test=2974 (70%, 12%, 18%)

from sklearn.model_selection import train_test_split

# First split: train vs (val+test)
train_clusters, temp_clusters = train_test_split(
    cluster_df,
    test_size=0.30,  # 30% for val+test
    stratify=cluster_df["majority_intent"],
    random_state=42
)

# Second split: val vs test from temp
val_clusters, test_clusters = train_test_split(
    temp_clusters,
    test_size=0.5,  # 50/50 of remaining = 15% each overall
    stratify=temp_clusters["majority_intent"],
    random_state=42
)

print(f"Train clusters: {len(train_clusters)}")
print(f"Val clusters: {len(val_clusters)}")
print(f"Test clusters: {len(test_clusters)}")

# Get indices for each split
train_indices = []
for _, row in train_clusters.iterrows():
    train_indices.extend(row["indices"])

val_indices = []
for _, row in val_clusters.iterrows():
    val_indices.extend(row["indices"])

test_indices = []
for _, row in test_clusters.iterrows():
    test_indices.extend(row["indices"])

print(f"Train samples: {len(train_indices)}")
print(f"Val samples: {len(val_indices)}")
print(f"Test samples: {len(test_indices)}")

# Verify no cluster crosses splits
train_clusters_set = set(train_clusters["cluster_id"])
val_clusters_set = set(val_clusters["cluster_id"])
test_clusters_set = set(test_clusters["cluster_id"])

assert train_clusters_set.isdisjoint(val_clusters_set)
assert train_clusters_set.isdisjoint(test_clusters_set)
assert val_clusters_set.isdisjoint(test_clusters_set)
print("✓ No cluster crosses splits")

# ============================================================
# 3. CREATE SPLIT DATAFRAMES
# ============================================================
train_df = all_data.loc[train_indices].copy()
val_df = all_data.loc[val_indices].copy()
test_df = all_data.loc[test_indices].copy()

# Reset indices
train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

# Verify class distribution
print("\n=== CLASS DISTRIBUTION ===")
for name, df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
    dist = df["intent"].value_counts().sort_index()
    print(f"{name}: {len(df)} samples, {len(dist)} classes")
    print(f"  Min class size: {dist.min()} ({NAMES[dist.idxmin()]})")
    print(f"  Max class size: {dist.max()} ({NAMES[dist.idxmax()]})")

# Check calendar intents specifically
cal_intents = {"calendar_query": 32, "calendar_set": 50, "calendar_remove": 30}
print("\n=== CALENDAR INTENTS IN NEW SPLITS ===")
for cal_name, cal_idx in cal_intents.items():
    train_count = (train_df["intent"] == cal_idx).sum()
    val_count = (val_df["intent"] == cal_idx).sum()
    test_count = (test_df["intent"] == cal_idx).sum()
    print(f"  {cal_name}: train={train_count}, val={val_count}, test={test_count}")

# ============================================================
# 4. SAVE SPLITS
# ============================================================
print("\n=== SAVING SPLITS ===")

# Save as parquet (preserve all columns except cluster_id and internal tracking)
drop_cols = ["original_split", "original_row_id", "cluster_id"]
train_df.drop(columns=drop_cols, inplace=True, errors="ignore")
val_df.drop(columns=drop_cols, inplace=True, errors="ignore")
test_df.drop(columns=drop_cols, inplace=True, errors="ignore")

train_df.to_parquet(OUTPUT_DIR / "leakage_free_splits" / "train.parquet", index=False)
val_df.to_parquet(OUTPUT_DIR / "leakage_free_splits" / "validation.parquet", index=False)
test_df.to_parquet(OUTPUT_DIR / "leakage_free_splits" / "test.parquet", index=False)

print("Saved:")
print(f"  {OUTPUT_DIR / 'leakage_free_splits' / 'train.parquet'}")
print(f"  {OUTPUT_DIR / 'leakage_free_splits' / 'validation.parquet'}")
print(f"  {OUTPUT_DIR / 'leakage_free_splits' / 'test.parquet'}")

# ============================================================
# 5. SAVE SPLIT STRATEGY DOCUMENTATION
# ============================================================
with open(OUTPUT_DIR / "split_strategy.md", "w", encoding="utf-8") as f:
    f.write("# Leakage-Free Split Strategy\n\n")
    f.write(f"**Generated:** 2026-12-08\n\n")
    f.write("## Methodology\n\n")
    f.write("1. **Exact duplicate clustering**: All identical utterances grouped into clusters\n")
    f.write("2. **Cluster-level assignment**: Entire clusters assigned to single splits\n")
    f.write("3. **Stratified group splitting**: Used majority intent per cluster for stratification\n")
    f.write("4. **Split ratios**: ~70% train, ~15% val, ~15% test\n\n")

    f.write("## Cluster Statistics\n\n")
    f.write(f"- Total clusters: {len(cluster_df)}\n")
    f.write(f"- Multi-sample clusters: {(cluster_counts > 1).sum()}\n")
    f.write(f"- Singleton clusters: {(cluster_counts == 1).sum()}\n")
    f.write(f"- Impure clusters (multiple intents): {impure_clusters}\n\n")

    f.write("## Split Sizes\n\n")
    f.write(f"- Train: {len(train_indices)} samples ({len(train_indices)/len(all_data)*100:.1f}%)\n")
    f.write(f"- Validation: {len(val_indices)} samples ({len(val_indices)/len(all_data)*100:.1f}%)\n")
    f.write(f"- Test: {len(test_indices)} samples ({len(test_indices)/len(all_data)*100:.1f}%)\n\n")

    f.write("## Class Distribution\n\n")
    for name, df in [("Train", train_df), ("Validation", val_df), ("Test", test_df)]:
        dist = df["intent"].value_counts().sort_index()
        f.write(f"### {name} ({len(df)} samples)\n")
        f.write(f"- Classes: {len(dist)}\n")
        f.write(f"- Min: {dist.min()} ({NAMES[dist.idxmin()]})\n")
        f.write(f"- Max: {dist.max()} ({NAMES[dist.idxmax()]})\n")
        f.write(f"- Classes < 10: {(dist < 10).sum()}\n")
        f.write(f"- Classes < 20: {(dist < 20).sum()}\n\n")

    f.write("## Calendar Intent Distribution\n\n")
    for cal_name, cal_idx in cal_intents.items():
        train_count = (train_df["intent"] == cal_idx).sum()
        val_count = (val_df["intent"] == cal_idx).sum()
        test_count = (test_df["intent"] == cal_idx).sum()
        f.write(f"- {cal_name}: train={train_count}, val={val_count}, test={test_count}\n")

    f.write("\n## Verification\n\n")
    f.write("- ✓ No exact duplicate cluster crosses train/val/test splits\n")
    f.write("- ✓ Stratified by majority intent per cluster\n")
    f.write("- ✓ Original data preserved in `raw/`\n")
    f.write("- ✓ New splits stored in `experiments/dataset_audit/leakage_free_splits/`\n")

    f.write("\n## Limitations\n\n")
    f.write("- Only exact duplicates are grouped; lexical/semantic near-duplicates may still cross splits\n")
    f.write("- Impure clusters (multiple intents) assigned based on majority intent\n")
    f.write("- Semantic near-duplicate analysis pending (see cluster_analysis.md)\n")

print("\nDone!")