#!/usr/bin/env python3
"""
Efficient semantic near-duplicate detection for MASSIVE Arabic.
Computes MARBERTv2 embeddings on GPU, then uses batched cosine similarity search.
Outputs: checkpoint_semantic.json, updates leakage_report.json
"""
import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'

import pandas as pd
import pyarrow.parquet as pq
import json
import numpy as np
from pathlib import Path
from collections import defaultdict, Counter
from transformers import AutoTokenizer, AutoModel, AutoConfig
import torch
import gc
import sys

ROOT = Path("raw/massive_ar/ar-SA")
OUTPUT_DIR = Path("experiments/dataset_audit")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def log(msg):
    print(msg, flush=True)
    sys.stdout.flush()

# Load label names
log("Loading label names...")
meta = pq.read_schema(ROOT / "train" / "0000.parquet").metadata or {}
NAMES = json.loads(meta[b"huggingface"].decode())["info"]["features"]["intent"]["names"]
log(f"Loaded {len(NAMES)} labels")

# Load all splits
data = {}
for split in ["train", "validation", "test"]:
    df = pd.read_parquet(ROOT / split / "0000.parquet")
    df["split"] = split
    df["row_id"] = range(len(df))
    data[split] = df

all_data = pd.concat([data["train"], data["validation"], data["test"]], ignore_index=True)
log(f"Total samples: {len(all_data)}")

# ============================================================
# 1. COMPUTE EMBEDDINGS (CPU - safer for 4GB GPU)
# ============================================================
device = "cpu"  # Use CPU to avoid OOM on 4GB GPU
log(f"Loading MARBERTv2 on {device}...")
model_path = r"C:\Users\saleh\.cache\huggingface\hub\models--UBC-NLP--MARBERTv2\snapshots\fresh"
tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
config = AutoConfig.from_pretrained(model_path, local_files_only=True)
model = AutoModel.from_config(config)
# Load state dict and strip bert. prefix
import torch
state_path = model_path + r"\pytorch_model.bin"
state = torch.load(state_path, map_location='cpu')
new_state = {k.replace('bert.', ''): v for k, v in state.items()}
model.load_state_dict(new_state, strict=False)
model = model.to(device)
model.eval()

log("Computing embeddings...")
embeddings = []
batch_size = 64  # Larger batch for GPU efficiency
with torch.no_grad():
    for i in range(0, len(all_data), batch_size):
        batch_texts = all_data["utt"].iloc[i:i+batch_size].tolist()
        inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        outputs = model(**inputs)
        cls_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        embeddings.append(cls_emb)
        if i % 2000 == 0:
            log(f"  Processed {i}/{len(all_data)}")

embeddings = np.vstack(embeddings).astype('float32')
log(f"Embeddings shape: {embeddings.shape}")

# Normalize for cosine similarity
norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
embeddings = embeddings / (norms + 1e-10)

# Save embeddings
np.save(OUTPUT_DIR / "embeddings.npy", embeddings)
log("Embeddings saved to disk")

del model
del tokenizer
gc.collect()
torch.cuda.empty_cache()

# ============================================================
# 2. BATCHED COSINE SIMILARITY SEARCH
# ============================================================
log("\n=== BATCHED SEMANTIC SEARCH ===")
threshold = 0.9  # cosine similarity threshold
top_k = 10  # Check top 10 neighbors

# Process in chunks to avoid O(n²) memory
chunk_size = 1000
semantic_pairs = []

for chunk_start in range(0, len(embeddings), chunk_size):
    chunk_end = min(chunk_start + chunk_size, len(embeddings))
    chunk_emb = embeddings[chunk_start:chunk_end]

    # Compute cosine similarity: chunk_emb @ embeddings.T
    # Result shape: (chunk_size, n_total)
    sims = chunk_emb @ embeddings.T  # (chunk_size, n_total)

    # For each row in chunk, find top-k (excluding self)
    for local_idx in range(chunk_end - chunk_start):
        global_idx = chunk_start + local_idx
        row_sims = sims[local_idx]

        # Get top-k+1 (including self)
        top_indices = np.argpartition(row_sims, -(top_k + 1))[-(top_k + 1):]
        top_indices = top_indices[np.argsort(row_sims[top_indices])[::-1]]  # Sort descending

        for rank, j in enumerate(top_indices):
            if j == global_idx:
                continue  # Skip self
            if rank >= top_k:
                break
            sim = float(row_sims[j])
            if sim >= threshold and j > global_idx:  # Only keep j > i to avoid duplicates
                semantic_pairs.append({
                    "idx_1": int(global_idx),
                    "idx_2": int(j),
                    "text_1": all_data.iloc[global_idx]["utt"],
                    "text_2": all_data.iloc[j]["utt"],
                    "split_1": all_data.iloc[global_idx]["split"],
                    "split_2": all_data.iloc[j]["split"],
                    "intent_1": int(all_data.iloc[global_idx]["intent"]),
                    "intent_2": int(all_data.iloc[j]["intent"]),
                    "intent_name_1": NAMES[int(all_data.iloc[global_idx]["intent"])],
                    "intent_name_2": NAMES[int(all_data.iloc[j]["intent"])],
                    "cosine_similarity": sim,
                    "label_conflict": int(all_data.iloc[global_idx]["intent"]) != int(all_data.iloc[j]["intent"]),
                    "split_crossing": all_data.iloc[global_idx]["split"] != all_data.iloc[j]["split"]
                })

    if chunk_start % 5000 == 0:
        log(f"  Processed chunk {chunk_start}-{chunk_end} / {len(embeddings)}, pairs so far: {len(semantic_pairs)}")

log(f"Semantic near-duplicate pairs (cosine >= 0.9): {len(semantic_pairs)}")
conflict_sem = [p for p in semantic_pairs if p["label_conflict"]]
cross_split_sem = [p for p in semantic_pairs if p["split_crossing"]]
log(f"  Label conflicts: {len(conflict_sem)}")
log(f"  Cross-split: {len(cross_split_sem)}")

# Save checkpoint
with open(OUTPUT_DIR / "checkpoint_semantic.json", "w", encoding="utf-8") as f:
    json.dump({"semantic_near_duplicates": semantic_pairs}, f, ensure_ascii=False, indent=2)
log("Saved checkpoint_semantic.json")

# ============================================================
# 3. UPDATE LEAKAGE REPORT
# ============================================================
log("\n=== UPDATING LEAKAGE REPORT ===")
with open(OUTPUT_DIR / "leakage_report.json", "r", encoding="utf-8") as f:
    report = json.load(f)

# Replace empty semantic arrays
report["semantic_near_duplicates"] = semantic_pairs
report["summary"]["semantic_pairs"] = len(semantic_pairs)
report["summary"]["semantic_conflicts"] = len(conflict_sem)
report["summary"]["semantic_cross_split"] = len(cross_split_sem)
report["summary"].pop("note", None)  # Remove the "pending" note

with open(OUTPUT_DIR / "leakage_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
log("Updated leakage_report.json")

# ============================================================
# 4. UPDATE NEAR_DUPLICATE_PAIRS.JSON
# ============================================================
with open(OUTPUT_DIR / "near_duplicate_pairs.json", "r", encoding="utf-8") as f:
    near_dup = json.load(f)

near_dup["semantic"] = semantic_pairs

with open(OUTPUT_DIR / "near_duplicate_pairs.json", "w", encoding="utf-8") as f:
    json.dump(near_dup, f, ensure_ascii=False, indent=2)
log("Updated near_duplicate_pairs.json")

# ============================================================
# 5. UPDATE CLUSTER_ANALYSIS.MD
# ============================================================
with open(OUTPUT_DIR / "cluster_analysis.md", "r", encoding="utf-8") as f:
    cluster_md = f.read()

# Replace the semantic section
import re
new_sem_section = f"""## Semantic Near-Duplicates (MARBERTv2 embeddings + batched cosine, cosine >= 0.9)

- Pairs found: {len(semantic_pairs)}
- Label conflicts: {len(conflict_sem)}
- Cross-split pairs: {len(cross_split_sem)}

"""

if semantic_pairs:
    new_sem_section += "### Top 20 Highest Similarity Pairs\n\n"
    sorted_sem = sorted(semantic_pairs, key=lambda x: x["cosine_similarity"], reverse=True)[:20]
    for p in sorted_sem:
        new_sem_section += f"- **Cosine: {p['cosine_similarity']:.4f}**"
        new_sem_section += f" | Conflict: {p['label_conflict']} | Cross-split: {p['split_crossing']}\n"
        new_sem_section += f"  - [{p['intent_name_1']}] {p['text_1'][:100]}\n"
        new_sem_section += f"  - [{p['intent_name_2']}] {p['text_2'][:100]}\n\n"

new_sem_section += "## Conflicting-Intent Clusters Summary\n\n"
exact_conflicts = [g for g in report["exact_duplicates"] if g["label_conflict"]]
new_sem_section += f"### Exact duplicate conflicts: {len(exact_conflicts)}\n"
for g in exact_conflicts[:10]:
    new_sem_section += f"- `{g['text'][:100]}` -> labels: {[m['intent_name'] for m in g['members']]}\n"

new_sem_section += f"\n### Lexical near-duplicate conflicts: {len([p for p in report['lexical_near_duplicates'] if p['label_conflict']])}\n"
for p in [p for p in report['lexical_near_duplicates'] if p['label_conflict']][:10]:
    new_sem_section += f"- [{p['intent_name_1']}] vs [{p['intent_name_2']}] (score={p['combined_score']:.3f})\n"
    new_sem_section += f"  - `{p['text_1'][:100]}`\n"
    new_sem_section += f"  - `{p['text_2'][:100]}`\n"

new_sem_section += f"\n### Semantic near-duplicate conflicts: {len(conflict_sem)}\n"
for p in conflict_sem[:10]:
    new_sem_section += f"- [{p['intent_name_1']}] vs [{p['intent_name_2']}] (cosine={p['cosine_similarity']:.4f})\n"
    new_sem_section += f"  - `{p['text_1'][:100]}`\n"
    new_sem_section += f"  - `{p['text_2'][:100]}`\n"

# Replace from "## Semantic Near-Duplicates" to end
pattern = r"(## Semantic Near-Duplicates.*?)(?=## Conflicting-Intent Clusters Summary|$)"
cluster_md = re.sub(pattern, new_sem_section, cluster_md, flags=re.DOTALL)

with open(OUTPUT_DIR / "cluster_analysis.md", "w", encoding="utf-8") as f:
    f.write(cluster_md)
log("Updated cluster_analysis.md")

log("\n=== DONE ===")