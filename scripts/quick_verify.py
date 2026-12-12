#!/usr/bin/env python3
"""Quick verification of training pipeline on leakage-free splits."""
import os
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Force CPU

import argparse, json, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq, torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="UBC-NLP/MARBERTv2")
ap.add_argument("--data-dir", type=str, default="experiments/dataset_audit/leakage_free_splits")
ap.add_argument("--max-len", type=int, default=48)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--steps", type=int, default=50)  # Quick test: 50 steps
args = ap.parse_args()

ROOT = Path(args.data_dir)
MAX_LEN = args.max_len
BATCH = args.batch

# Load label names from original data
ORIGINAL_ROOT = Path("raw/massive_ar/ar-SA")
meta = pq.read_schema(ORIGINAL_ROOT / "train" / "0000.parquet").metadata or {}
NAMES = json.loads(meta[b"huggingface"].decode())["info"]["features"]["intent"]["names"]
NUM_LABELS = len(NAMES)

def load(split):
    p1 = ROOT / split / "0000.parquet"
    p2 = ROOT / f"{split}.parquet"
    if p1.exists():
        df = pd.read_parquet(p1)
    elif p2.exists():
        df = pd.read_parquet(p2)
    else:
        raise FileNotFoundError(f"Could not find {split} data at {p1} or {p2}")
    return df["utt"].astype(str).str.strip().tolist(), df["intent"].astype(int).tolist()

print(f"Loading data from {ROOT}...")
data = {s: load(s) for s in ("train", "validation", "test")}
print(f"Train: {len(data['train'][1])}, Val: {len(data['validation'][1])}, Test: {len(data['test'][1])}")

tok = AutoTokenizer.from_pretrained(args.model)
enc = lambda X: tok(X, padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")
etr, eva, ete = enc(data["train"][0]), enc(data["validation"][0]), enc(data["test"][0])
ytr = torch.tensor(data["train"][1])
yva = data["validation"][1]
yte = data["test"][1]
dev = "cpu"
n_train = len(data["train"][1])

print(f"Loading model {args.model}...")
model = AutoModelForSequenceClassification.from_pretrained(
    args.model, num_labels=NUM_LABELS, id2label=dict(enumerate(NAMES)),
    label2id={m: i for i, m in enumerate(NAMES)}).to(dev)

print(f"Running {args.steps} training steps...")
model.train()
opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
total_steps = args.steps
warmup_steps = int(0.1 * total_steps)
sch = get_linear_schedule_with_warmup(opt, warmup_steps, total_steps)

t0 = time.time()
for step in range(args.steps):
    idx = torch.randperm(n_train)[:BATCH]
    batch = {k: v[idx].to(dev) for k, v in etr.items()}
    labels = ytr[idx].to(dev)
    outputs = model(**batch, labels=labels)
    loss = outputs.loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sch.step()
    opt.zero_grad()
    if step % 10 == 0:
        print(f"  Step {step}/{args.steps}, loss={loss.item():.4f}")

print(f"Training {args.steps} steps took {time.time() - t0:.1f}s")

# Quick validation
print("Running validation...")
model.eval()
def get_logits(model, enc, n, dev):
    out = []
    with torch.no_grad():
        for i in range(0, n, 64):
            b = {k: v[i:i + 64].to(dev) for k, v in enc.items()}
            out.append(model(**b).logits.float().cpu().numpy())
    return np.concatenate(out)

lv = get_logits(model, eva, len(yva), dev)
p = lv.argmax(1)
val_acc = accuracy_score(yva, p)
val_f1 = f1_score(yva, p, average="macro")
print(f"Validation: acc={val_acc:.4f}, macro-F1={val_f1:.4f}")

# Per-class validation F1 for calendar intents
cal_indices = [32, 50, 30]  # calendar_query, calendar_set, calendar_remove
cal_names = ["calendar_query", "calendar_set", "calendar_remove"]
for ci, cn in zip(cal_indices, cal_names):
    if ci < NUM_LABELS:
        mask = np.array(yva) == ci
        if mask.sum() > 0:
            cal_f1 = f1_score(np.array(yva)[mask], p[mask], average="macro")
            print(f"  {cn} val F1: {cal_f1:.4f} (support={mask.sum()})")

print("SUCCESS: Pipeline verified!")