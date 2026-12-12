#!/usr/bin/env python3
"""Run a single training experiment on leakage-free splits."""
import os
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Force CPU

import argparse, json, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq, torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="UBC-NLP/MARBERTv2")
ap.add_argument("--data-dir", type=str, default="experiments/dataset_audit/leakage_free_splits")
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tag", default="exp")
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--grad-accum", type=int, default=4)
ap.add_argument("--max-len", type=int, default=48)
ap.add_argument("--weight-decay", type=float, default=0.01)
ap.add_argument("--scheduler", type=str, default="linear", choices=["linear", "cosine"])
ap.add_argument("--warmup", type=float, default=0.1)
ap.add_argument("--class-weights", type=str, default=None, choices=[None, "inv_freq", "inv_sqrt", "cb"])
ap.add_argument("--focal-gamma", type=float, default=0.0)
args = ap.parse_args()

ROOT = Path(args.data_dir)
MAX_LEN = args.max_len
BATCH = args.batch
GRAD_ACCUM = args.grad_accum
EFFECTIVE_BATCH = BATCH * GRAD_ACCUM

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

# Compute class weights if requested
class_weights_tensor = None
if args.class_weights:
    train_counts = np.bincount(data["train"][1], minlength=NUM_LABELS).astype(float)
    if args.class_weights == "inv_freq":
        weights = 1.0 / np.maximum(train_counts, 1)
    elif args.class_weights == "inv_sqrt":
        weights = 1.0 / np.sqrt(np.maximum(train_counts, 1))
    elif args.class_weights == "cb":
        beta = 0.9999
        effective_num = (1 - beta ** train_counts) / (1 - beta)
        weights = 1.0 / effective_num
    weights = weights / weights.sum() * NUM_LABELS
    class_weights_tensor = torch.tensor(weights, dtype=torch.float32).to(dev)
    print(f"Class weights ({args.class_weights}): min={weights.min():.4f}, max={weights.max():.4f}")

# Focal loss function
def focal_loss(logits, labels, gamma=2.0, weight=None):
    ce = torch.nn.functional.cross_entropy(logits, labels, weight=weight, reduction="none")
    pt = torch.exp(-ce)
    fl = ((1 - pt) ** gamma) * ce
    return fl.mean()

def get_logits(model, enc, n, dev):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, n, 64):
            b = {k: v[i:i + 64].to(dev) for k, v in enc.items()}
            out.append(model(**b).logits.float().cpu().numpy())
    return np.concatenate(out)

random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

print(f"Loading model {args.model}...")
model = AutoModelForSequenceClassification.from_pretrained(
    args.model, num_labels=NUM_LABELS, id2label=dict(enumerate(NAMES)),
    label2id={m: i for i, m in enumerate(NAMES)}).to(dev)

steps_per_epoch = (n_train + EFFECTIVE_BATCH - 1) // EFFECTIVE_BATCH
total_steps = args.epochs * steps_per_epoch
warmup_steps = int(args.warmup * total_steps)

print(f"Steps per epoch: {steps_per_epoch}, Total steps: {total_steps}, Warmup: {warmup_steps}")
print(f"Batch: {BATCH}, Grad accum: {GRAD_ACCUM}, Effective batch: {EFFECTIVE_BATCH}")

opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

if args.scheduler == "linear":
    sch = get_linear_schedule_with_warmup(opt, warmup_steps, total_steps)
else:
    sch = get_cosine_schedule_with_warmup(opt, warmup_steps, total_steps)

t0 = time.time()
for ep in range(args.epochs):
    model.train()
    perm = torch.randperm(n_train)
    total_loss = 0.0
    opt.zero_grad()
    ep_start = time.time()
    step_count = 0

    for i in range(0, n_train, BATCH):
        idx = perm[i:i + BATCH]
        batch = {k: v[idx].to(dev) for k, v in etr.items()}
        labels = ytr[idx].to(dev)

        outputs = model(**batch, labels=labels)
        logits = outputs.logits

        if args.focal_gamma > 0:
            loss = focal_loss(logits, labels, gamma=args.focal_gamma, weight=class_weights_tensor)
        else:
            loss = outputs.loss
            if class_weights_tensor is not None:
                loss = torch.nn.functional.cross_entropy(logits, labels, weight=class_weights_tensor)

        loss = loss / GRAD_ACCUM
        loss.backward()
        total_loss += loss.item() * len(idx) * GRAD_ACCUM
        step_count += 1

        if step_count % GRAD_ACCUM == 0 or (i + BATCH) >= n_train:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            opt.zero_grad()

    # Validation
    lv = get_logits(model, eva, len(yva), dev)
    p = lv.argmax(1)
    val_acc = accuracy_score(yva, p)
    val_f1 = f1_score(yva, p, average="macro")
    ep_time = time.time() - ep_start
    print(f"Epoch {ep + 1}/{args.epochs}: loss={total_loss / n_train:.4f} | val acc={val_acc:.4f} macro-F1={val_f1:.4f} | time={ep_time:.1f}s")

    # Per-class validation F1 for calendar intents (CORRECTED)
    cal_indices = [32, 50, 30]  # calendar_query, calendar_set, calendar_remove
    cal_names = ["calendar_query", "calendar_set", "calendar_remove"]
    # Compute per-class F1 across ALL validation samples (correct method)
    cal_f1s = f1_score(yva, p, labels=cal_indices, average=None, zero_division=0)
    for ci, cn, cf1 in zip(cal_indices, cal_names, cal_f1s):
        if ci < NUM_LABELS:
            support = int((np.array(yva) == ci).sum())
            print(f"  {cn} val F1: {cf1:.4f} (support={support})")

total_time = time.time() - t0
print(f"Total training time: {total_time:.1f}s")

# Save validation logits
D = Path("data/derived"); D.mkdir(parents=True, exist_ok=True)
np.save(D / f"massive_{args.tag}_seed{args.seed}_val_logits.npy", lv)
print(f"Saved validation logits to {D / f'massive_{args.tag}_seed{args.seed}_val_logits.npy'}")

print(f"Experiment {args.tag} seed {args.seed} DONE | final val acc={val_acc:.4f} macro-F1={val_f1:.4f}")