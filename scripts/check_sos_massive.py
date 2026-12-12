import os
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
import sys
from collections import Counter
from pathlib import Path
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from route_command import rule_route

P = "models/kandil7_marbert"
tok = AutoTokenizer.from_pretrained(P)
model = AutoModelForSequenceClassification.from_pretrained(P).eval()
dev = "cuda" if torch.cuda.is_available() else "cpu"
model.to(dev)

ROOT = Path("raw/massive_ar/ar-SA")
texts = []
for split in ("train", "validation"):            # الـ test مقفول
    texts += pd.read_parquet(ROOT / split / "0000.parquet")["utt"].astype(str).str.strip().tolist()
n = len(texts)

labels, probs = [], []
with torch.no_grad():
    for i in range(0, n, 64):
        enc = tok(texts[i:i + 64], padding=True, truncation=True, max_length=32, return_tensors="pt").to(dev)
        p = model(**enc).logits.softmax(-1).cpu()
        conf, idx = p.max(-1)
        labels += [model.config.id2label[int(j)] for j in idx]
        probs += conf.tolist()

routed_by_rule = [rule_route(t) is not None for t in texts]
sos = [(t, p) for t, l, p, r in zip(texts, labels, probs, routed_by_rule) if l == "emergency" and not r]

out = [f"MASSIVE ar-SA train+validation (n={n}), none of which has an emergency intent",
       f"model-only label distribution: {dict(Counter(labels).most_common())}",
       f"routed by rules (not model): {sum(routed_by_rule)}",
       f"FINAL routed to SOS: {len(sos)} / {n} = {len(sos) / n:.2%}"]
for th in (0.9, 0.95, 0.99):
    k = sum(p >= th for _, p in sos)
    out.append(f"  of those, confidence >= {th}: {k}")
out.append("--- 25 highest-confidence SOS routings ---")
for t, p in sorted(sos, key=lambda x: -x[1])[:25]:
    out.append(f"  {p:.2f} | {t}")

Path("data/derived").mkdir(parents=True, exist_ok=True)
Path("data/derived/sos_check_massive.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out[:8]))
sys.stdout.flush()
os._exit(0)