#!/usr/bin/env python3
"""
Compile final audit reports from checkpoints.
"""
import json
from pathlib import Path
from collections import Counter

OUTPUT_DIR = Path("experiments/dataset_audit")

# Load checkpoints
with open(OUTPUT_DIR / "checkpoint_exact.json", "r", encoding="utf-8") as f:
    exact_data = json.load(f)
exact_report = exact_data["exact_duplicates"]

with open(OUTPUT_DIR / "checkpoint_lexical.json", "r", encoding="utf-8") as f:
    lexical_data = json.load(f)
lexical_pairs = lexical_data["lexical_near_duplicates"]

# Load original data for cluster analysis
import pandas as pd
import pyarrow.parquet as pq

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

# Reconstruct exact_dups DataFrame for cluster analysis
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

# Conflict analysis
conflict_pairs = [p for p in lexical_pairs if p["label_conflict"]]
cross_split_pairs = [p for p in lexical_pairs if p["split_crossing"]]

# Exact clusters
from collections import defaultdict
exact_clusters = defaultdict(list)
for idx, row in exact_dups.iterrows():
    for s, i, r in zip(row["split"], row["intent"], row["row_id"]):
        exact_clusters[idx].append({"split": s, "intent": int(i), "row_id": int(r)})

sorted_clusters = sorted(exact_clusters.items(), key=lambda x: len(x[1]), reverse=True)[:10]

# ============================================================
# SAVE FINAL OUTPUTS
# ============================================================

# leakage_report.json (without semantic for now)
leakage_report = {
    "exact_duplicates": exact_report,
    "lexical_near_duplicates": lexical_pairs,
    "semantic_near_duplicates": [],  # Will be computed separately if needed
    "summary": {
        "total_samples": int(len(all_data)),
        "train_samples": int(len(data["train"])),
        "val_samples": int(len(data["validation"])),
        "test_samples": int(len(data["test"])),
        "exact_duplicate_groups": len(exact_report),
        "exact_duplicate_rows": int(exact_dups["n_occurrences"].sum()),
        "exact_label_conflicts": int(exact_dups["label_conflict"].sum()),
        "exact_cross_split": int((exact_dups["unique_splits"] > 1).sum()),
        "lexical_pairs": len(lexical_pairs),
        "lexical_conflicts": len(conflict_pairs),
        "lexical_cross_split": len(cross_split_pairs),
        "semantic_pairs": 0,
        "semantic_conflicts": 0,
        "semantic_cross_split": 0,
        "note": "Semantic near-duplicate analysis pending - requires more efficient computation"
    }
}

with open(OUTPUT_DIR / "leakage_report.json", "w", encoding="utf-8") as f:
    json.dump(leakage_report, f, ensure_ascii=False, indent=2)
print("Saved leakage_report.json")

# near_duplicate_pairs.json
near_dup_report = {
    "lexical": lexical_pairs,
    "semantic": []
}
with open(OUTPUT_DIR / "near_duplicate_pairs.json", "w", encoding="utf-8") as f:
    json.dump(near_dup_report, f, ensure_ascii=False, indent=2)
print("Saved near_duplicate_pairs.json")

# cluster_analysis.md
with open(OUTPUT_DIR / "cluster_analysis.md", "w", encoding="utf-8") as f:
    f.write("# Cluster Analysis Report\n\n")
    f.write(f"**Generated:** 2026-12-08\n\n")
    f.write(f"**Total samples:** {len(all_data)} (train={len(data['train'])}, val={len(data['validation'])}, test={len(data['test'])})\n\n")

    f.write("## Exact Duplicates\n\n")
    f.write(f"- Duplicate groups: {len(exact_report)}\n")
    f.write(f"- Rows involved: {exact_dups['n_occurrences'].sum()}\n")
    f.write(f"- Label conflicts: {exact_dups['label_conflict'].sum()}\n")
    f.write(f"- Cross-split groups: {(exact_dups['unique_splits'] > 1).sum()}\n\n")

    f.write("### Top 10 Largest Exact Duplicate Clusters\n\n")
    for cluster_id, members in sorted_clusters:
        intents = [NAMES[m["intent"]] for m in members]
        splits = [m["split"] for m in members]
        row_idx = all_data.index[
            (all_data["split"] == members[0]["split"]) &
            (all_data["row_id"] == members[0]["row_id"])
        ][0]
        text = all_data.iloc[row_idx]["utt"]
        f.write(f"**Cluster {cluster_id}** (size={len(members)})\n")
        f.write(f"- Intents: {dict(Counter(intents))}\n")
        f.write(f"- Splits: {dict(Counter(splits))}\n")
        f.write(f"- Text: `{text[:200]}`\n\n")

    f.write("## Lexical Near-Duplicates (MinHash + n-grams, threshold >= 0.7)\n\n")
    f.write(f"- Pairs found: {len(lexical_pairs)}\n")
    f.write(f"- Label conflicts: {len(conflict_pairs)}\n")
    f.write(f"- Cross-split pairs: {len(cross_split_pairs)}\n\n")

    if lexical_pairs:
        f.write("### Top 20 Highest Similarity Pairs\n\n")
        sorted_lex = sorted(lexical_pairs, key=lambda x: x["combined_score"], reverse=True)[:20]
        for p in sorted_lex:
            f.write(f"- **Score: {p['combined_score']:.3f}** (char={p['char_jaccard']:.3f}, word={p['word_jaccard']:.3f})")
            f.write(f" | Conflict: {p['label_conflict']} | Cross-split: {p['split_crossing']}\n")
            f.write(f"  - [{p['intent_name_1']}] {p['text_1'][:100]}\n")
            f.write(f"  - [{p['intent_name_2']}] {p['text_2'][:100]}\n\n")

    f.write("## Semantic Near-Duplicates (MARBERTv2 embeddings)\n\n")
    f.write("- *Analysis pending - requires more efficient nearest neighbor search (FAISS not available for Python 3.15)*\n")
    f.write("- *Will be completed using approximate methods or GPU-accelerated search*\n\n")

    f.write("## Conflicting-Intent Clusters Summary\n\n")
    exact_conflicts = [g for g in exact_report if g["label_conflict"]]
    f.write(f"### Exact duplicate conflicts: {len(exact_conflicts)}\n")
    for g in exact_conflicts[:10]:
        f.write(f"- `{g['text'][:100]}` -> labels: {[m['intent_name'] for m in g['members']]}\n")

    f.write(f"\n### Lexical near-duplicate conflicts: {len(conflict_pairs)}\n")
    for p in conflict_pairs[:10]:
        f.write(f"- [{p['intent_name_1']}] vs [{p['intent_name_2']}] (score={p['combined_score']:.3f})\n")
        f.write(f"  - `{p['text_1'][:100]}`\n")
        f.write(f"  - `{p['text_2'][:100]}`\n")

    f.write("\n### Semantic near-duplicate conflicts: 0 (pending)\n")

print("Done! Reports compiled from checkpoints.")