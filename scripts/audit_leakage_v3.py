#!/usr/bin/env python3
"""
Complete dataset leakage audit for MASSIVE Arabic (ar-SA) - Optimized version.
Uses FAISS for efficient semantic similarity search.
Outputs: leakage_report.json, near_duplicate_pairs.json, cluster_analysis.md
"""
import pandas as pd
import pyarrow.parquet as pq
import json
from pathlib import Path
from collections import defaultdict, Counter
from datasketch import MinHash, MinHashLSH
import numpy as np
from transformers import AutoTokenizer, AutoModel
import torch
import warnings
import sys
import traceback
import gc

warnings.filterwarnings("ignore")

ROOT = Path("raw/massive_ar/ar-SA")
OUTPUT_DIR = Path("experiments/dataset_audit")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def log(msg):
    print(msg, flush=True)
    sys.stdout.flush()

def save_checkpoint(data, name):
    with open(OUTPUT_DIR / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    log(f"Checkpoint saved: {name}.json")

try:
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
        log(f"  {split}: {len(df)} samples")

    all_data = pd.concat([data["train"], data["validation"], data["test"]], ignore_index=True)
    log(f"Total samples: {len(all_data)}")

    # ============================================================
    # 1. EXACT DUPLICATES
    # ============================================================
    log("\n=== EXACT DUPLICATES ===")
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
    log(f"Exact duplicate groups: {len(exact_dups)}")
    log(f"  Total rows involved: {exact_dups['n_occurrences'].sum()}")
    log(f"  Groups with label conflicts: {exact_dups['label_conflict'].sum()}")
    log(f"  Groups crossing splits: {(exact_dups['unique_splits'] > 1).sum()}")

    exact_report = []
    for _, row in exact_dups.iterrows():
        group_info = {
            "text": row["utt"],
            "n_occurrences": int(row["n_occurrences"]),
            "members": [
                {"split": s, "intent": int(i), "intent_name": NAMES[int(i)], "row_id": int(r)}
                for s, i, r in zip(row["split"], row["intent"], row["row_id"])
            ],
            "unique_labels": int(row["unique_labels"]),
            "unique_splits": int(row["unique_splits"]),
            "label_conflict": bool(row["label_conflict"]),
            "split_crossing": bool(row["unique_splits"] > 1),
            "similarity_type": "exact"
        }
        exact_report.append(group_info)

    save_checkpoint({"exact_duplicates": exact_report}, "checkpoint_exact")

    # ============================================================
    # 2. NEAR-DUPLICATES (LEXICAL) - MinHash + n-grams
    # ============================================================
    log("\n=== NEAR-DUPLICATES (LEXICAL) ===")

    def get_ngrams(text, n=3):
        text = text.lower().strip()
        return [text[i:i+n] for i in range(len(text) - n + 1)]

    def get_word_ngrams(text, n=2):
        words = text.lower().strip().split()
        return [" ".join(words[i:i+n]) for i in range(len(words) - n + 1)]

    log("Building MinHash signatures...")
    minhashes = {}
    for idx, row in all_data.iterrows():
        m = MinHash(num_perm=128)
        for ngram in get_ngrams(row["utt"], 3):
            m.update(ngram.encode('utf-8'))
        for ngram in get_word_ngrams(row["utt"], 2):
            m.update(ngram.encode('utf-8'))
        minhashes[idx] = m

    log("Building LSH index...")
    lsh = MinHashLSH(threshold=0.7, num_perm=128)
    for idx, mh in minhashes.items():
        lsh.insert(str(idx), mh)

    log("Finding candidate pairs...")
    candidate_pairs = set()
    for idx, mh in minhashes.items():
        results = lsh.query(mh)
        for r in results:
            j = int(r)
            if j > idx:
                candidate_pairs.add((idx, j))

    log(f"Candidate pairs from LSH: {len(candidate_pairs)}")

    lexical_pairs = []
    for i, j in candidate_pairs:
        text_i = all_data.iloc[i]["utt"]
        text_j = all_data.iloc[j]["utt"]

        set_i = set(get_ngrams(text_i, 3))
        set_j = set(get_ngrams(text_j, 3))
        char_jaccard = len(set_i & set_j) / len(set_i | set_j) if (set_i | set_j) else 0

        set_i_w = set(get_word_ngrams(text_i, 2))
        set_j_w = set(get_word_ngrams(text_j, 2))
        word_jaccard = len(set_i_w & set_j_w) / len(set_i_w | set_j_w) if (set_i_w | set_j_w) else 0

        combined = max(char_jaccard, word_jaccard)

        if combined >= 0.7:
            lexical_pairs.append({
                "idx_1": int(i),
                "idx_2": int(j),
                "text_1": text_i,
                "text_2": text_j,
                "split_1": all_data.iloc[i]["split"],
                "split_2": all_data.iloc[j]["split"],
                "intent_1": int(all_data.iloc[i]["intent"]),
                "intent_2": int(all_data.iloc[j]["intent"]),
                "intent_name_1": NAMES[int(all_data.iloc[i]["intent"])],
                "intent_name_2": NAMES[int(all_data.iloc[j]["intent"])],
                "char_jaccard": float(char_jaccard),
                "word_jaccard": float(word_jaccard),
                "combined_score": float(combined),
                "label_conflict": int(all_data.iloc[i]["intent"]) != int(all_data.iloc[j]["intent"]),
                "split_crossing": all_data.iloc[i]["split"] != all_data.iloc[j]["split"]
            })

    log(f"Near-duplicate pairs (>=0.7): {len(lexical_pairs)}")
    conflict_pairs = [p for p in lexical_pairs if p["label_conflict"]]
    cross_split_pairs = [p for p in lexical_pairs if p["split_crossing"]]
    log(f"  Label conflicts: {len(conflict_pairs)}")
    log(f"  Cross-split: {len(cross_split_pairs)}")

    save_checkpoint({"lexical_near_duplicates": lexical_pairs}, "checkpoint_lexical")

    # ============================================================
    # 3. NEAR-DUPLICATES (SEMANTIC) - MARBERTv2 embeddings + FAISS
    # ============================================================
    log("\n=== NEAR-DUPLICATES (SEMANTIC) ===")

    # Check if FAISS is available
    try:
        import faiss
        HAS_FAISS = True
        log("FAISS available - using efficient nearest neighbor search")
    except ImportError:
        HAS_FAISS = False
        log("FAISS not available - installing...")
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "faiss-cpu", "-q"], check=True)
        import faiss
        HAS_FAISS = True
        log("FAISS installed successfully")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Loading MARBERTv2 on {device}...")
    tokenizer = AutoTokenizer.from_pretrained("UBC-NLP/MARBERTv2")
    model = AutoModel.from_pretrained("UBC-NLP/MARBERTv2").to(device)
    model.eval()

    log("Computing embeddings...")
    embeddings = []
    batch_size = 32
    with torch.no_grad():
        for i in range(0, len(all_data), batch_size):
            batch_texts = all_data["utt"].iloc[i:i+batch_size].tolist()
            inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
            outputs = model(**inputs)
            cls_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            embeddings.append(cls_emb)
            if i % 1000 == 0:
                log(f"  Processed {i}/{len(all_data)}")
    embeddings = np.vstack(embeddings).astype('float32')
    log(f"Embeddings shape: {embeddings.shape}")

    # Normalize for cosine similarity (FAISS inner product = cosine on normalized vectors)
    faiss.normalize_L2(embeddings)

    # Save embeddings
    np.save(OUTPUT_DIR / "embeddings.npy", embeddings)
    log("Embeddings saved to disk")

    del model
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    # Build FAISS index
    log("Building FAISS index...")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # Inner product = cosine on normalized vectors
    index.add(embeddings)
    log(f"Index built with {index.ntotal} vectors")

    # Search for nearest neighbors (k=10, excluding self)
    log("Searching for semantic near-duplicates...")
    k = 11  # +1 for self
    threshold = 0.9
    semantic_pairs = []

    # Process in batches for memory efficiency
    search_batch = 1000
    for i in range(0, len(embeddings), search_batch):
        end = min(i + search_batch, len(embeddings))
        batch_emb = embeddings[i:end]
        scores, indices = index.search(batch_emb, k)

        for local_idx in range(end - i):
            global_idx = i + local_idx
            # scores[local_idx][0] is self (score=1.0), skip it
            for rank in range(1, k):
                j = indices[local_idx][rank]
                score = scores[local_idx][rank]
                if score >= threshold and j > global_idx:  # Only keep j > i to avoid duplicates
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
                        "cosine_similarity": float(score),
                        "label_conflict": int(all_data.iloc[global_idx]["intent"]) != int(all_data.iloc[j]["intent"]),
                        "split_crossing": all_data.iloc[global_idx]["split"] != all_data.iloc[j]["split"]
                    })

        if i % 5000 == 0:
            log(f"  Processed {i}/{len(embeddings)}")

    log(f"Semantic near-duplicate pairs (cosine >= 0.9): {len(semantic_pairs)}")
    conflict_sem = [p for p in semantic_pairs if p["label_conflict"]]
    cross_split_sem = [p for p in semantic_pairs if p["split_crossing"]]
    log(f"  Label conflicts: {len(conflict_sem)}")
    log(f"  Cross-split: {len(cross_split_sem)}")

    save_checkpoint({"semantic_near_duplicates": semantic_pairs}, "checkpoint_semantic")

    # ============================================================
    # 4. CLUSTER ANALYSIS
    # ============================================================
    log("\n=== CLUSTER ANALYSIS ===")

    exact_clusters = defaultdict(list)
    for idx, row in exact_dups.iterrows():
        for s, i, r in zip(row["split"], row["intent"], row["row_id"]):
            exact_clusters[idx].append({"split": s, "intent": int(i), "row_id": int(r)})

    log(f"Exact duplicate clusters: {len(exact_clusters)}")
    cluster_sizes = [len(members) for members in exact_clusters.values()]
    log(f"  Cluster size distribution: min={min(cluster_sizes) if cluster_sizes else 0}, max={max(cluster_sizes) if cluster_sizes else 0}, mean={np.mean(cluster_sizes):.1f if cluster_sizes else 0}")
    log(f"  Clusters >= 5: {sum(1 for s in cluster_sizes if s >= 5)}")
    log(f"  Clusters >= 10: {sum(1 for s in cluster_sizes if s >= 10)}")

    sorted_clusters = sorted(exact_clusters.items(), key=lambda x: len(x[1]), reverse=True)[:10]
    log("\nTop 10 largest exact duplicate clusters:")
    for cluster_id, members in sorted_clusters:
        intents = [NAMES[m["intent"]] for m in members]
        splits = [m["split"] for m in members]
        row_idx = all_data.index[
            (all_data["split"] == members[0]["split"]) &
            (all_data["row_id"] == members[0]["row_id"])
        ][0]
        text = all_data.iloc[row_idx]["utt"]
        log(f"  Cluster {cluster_id}: size={len(members)}, intents={dict(Counter(intents))}, splits={dict(Counter(splits))}")
        log(f"    Text: {text[:100]}...")

    # ============================================================
    # 5. SAVE FINAL OUTPUTS
    # ============================================================
    log("\n=== SAVING FINAL OUTPUTS ===")

    leakage_report = {
        "exact_duplicates": exact_report,
        "lexical_near_duplicates": lexical_pairs,
        "semantic_near_duplicates": semantic_pairs,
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
            "semantic_pairs": len(semantic_pairs),
            "semantic_conflicts": len(conflict_sem),
            "semantic_cross_split": len(cross_split_sem)
        }
    }

    with open(OUTPUT_DIR / "leakage_report.json", "w", encoding="utf-8") as f:
        json.dump(leakage_report, f, ensure_ascii=False, indent=2)
    log(f"Saved leakage_report.json")

    near_dup_report = {
        "lexical": lexical_pairs,
        "semantic": semantic_pairs
    }
    with open(OUTPUT_DIR / "near_duplicate_pairs.json", "w", encoding="utf-8") as f:
        json.dump(near_dup_report, f, ensure_ascii=False, indent=2)
    log(f"Saved near_duplicate_pairs.json")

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

        f.write("## Semantic Near-Duplicates (MARBERTv2 embeddings + FAISS, cosine >= 0.9)\n\n")
        f.write(f"- Pairs found: {len(semantic_pairs)}\n")
        f.write(f"- Label conflicts: {len(conflict_sem)}\n")
        f.write(f"- Cross-split pairs: {len(cross_split_sem)}\n\n")

        if semantic_pairs:
            f.write("### Top 20 Highest Similarity Pairs\n\n")
            sorted_sem = sorted(semantic_pairs, key=lambda x: x["cosine_similarity"], reverse=True)[:20]
            for p in sorted_sem:
                f.write(f"- **Cosine: {p['cosine_similarity']:.4f}**")
                f.write(f" | Conflict: {p['label_conflict']} | Cross-split: {p['split_crossing']}\n")
                f.write(f"  - [{p['intent_name_1']}] {p['text_1'][:100]}\n")
                f.write(f"  - [{p['intent_name_2']}] {p['text_2'][:100]}\n\n")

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

        f.write(f"\n### Semantic near-duplicate conflicts: {len(conflict_sem)}\n")
        for p in conflict_sem[:10]:
            f.write(f"- [{p['intent_name_1']}] vs [{p['intent_name_2']}] (cosine={p['cosine_similarity']:.4f})\n")
            f.write(f"  - `{p['text_1'][:100]}`\n")
            f.write(f"  - `{p['text_2'][:100]}`\n")

    log("Done! Outputs saved to:", OUTPUT_DIR)

except Exception as e:
    log(f"ERROR: {e}")
    traceback.print_exc()
    sys.exit(1)