import os
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

import json, random, sys
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

MODEL = "UBC-NLP/MARBERT"
ROOT = Path("raw/egyptian-voice-commands/egyptian_voice_commands")
DROP = json.loads(Path("data/derived/kandil7_dedup_index.json").read_text(encoding="utf-8"))["drop"]
MAX_LEN, BATCH, LR, EPOCHS, SEED = 32, 16, 3e-5, 10, 0
OUT = Path("models/kandil7_marbert")

def load(name, apply_drop):
    X, y = [], []
    drop = set(DROP[name]) if apply_drop else set()
    for i, line in enumerate((ROOT / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()):
        if not line.strip() or i in drop:
            continue
        r = json.loads(line)
        try:
            label = json.loads(r["messages"][-1]["content"])["function"]
        except Exception:
            continue
        X.append(r["messages"][1]["content"].strip())
        y.append(label)
    return X, y

Xtr, ytr = load("train", True)
labels = sorted(set(ytr))
label2id = {l: i for i, l in enumerate(labels)}
id2label = {i: l for l, i in label2id.items()}

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
dev = "cuda"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL, num_labels=len(labels), id2label=id2label, label2id=label2id).to(dev)
enc = lambda X: tok(X, padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")

etr = enc(Xtr)
ytr_t = torch.tensor([label2id[t] for t in ytr])
n = len(Xtr)
steps = EPOCHS * ((n + BATCH - 1) // BATCH)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

model.train()
for ep in range(EPOCHS):
    perm = torch.randperm(n)
    total = 0.0
    for i in range(0, n, BATCH):
        idx = perm[i:i + BATCH]
        batch = {k: v[idx].to(dev) for k, v in etr.items()}
        loss = model(**batch, labels=ytr_t[idx].to(dev)).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step(); opt.zero_grad()
        total += loss.item() * len(idx)
    print(f"epoch {ep + 1}/{EPOCHS} train loss={total / n:.4f}", flush=True)

OUT.mkdir(parents=True, exist_ok=True)
model.save_pretrained(OUT)
tok.save_pretrained(OUT)
print("saved to", OUT, flush=True)

model.eval()
lines = [f"MARBERT fine-tuned on Kandil7 train (dedup, n={n}), seed={SEED}, epochs={EPOCHS}; saved to {OUT}"]
for name, drop in (("test_original", False), ("test_dedup", True)):
    X, y = load("test", drop)
    e = enc(X)
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), 32):
            b = {k: v[i:i + 32].to(dev) for k, v in e.items()}
            preds += model(**b).logits.argmax(-1).cpu().tolist()
    yt = [label2id[t] for t in y]
    lines.append(f"{name} (n={len(y)}): acc={accuracy_score(yt, preds):.3f} macro-F1={f1_score(yt, preds, average='macro'):.3f}")
Path("data/derived/kandil7_final_model_eval.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines), flush=True)
sys.stdout.flush()
os._exit(0)