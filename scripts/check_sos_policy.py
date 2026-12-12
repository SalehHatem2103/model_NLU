import os
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
import sys
from pathlib import Path
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sos_gate import gate

P = "models/kandil7_marbert"
tok = AutoTokenizer.from_pretrained(P)
model = AutoModelForSequenceClassification.from_pretrained(P).eval()    # CPU

ROOT = Path("raw/massive_ar/ar-SA")
texts = []
for split in ("train", "validation"):             # الـ test مقفول
    texts += pd.read_parquet(ROOT / split / "0000.parquet")["utt"].astype(str).str.strip().tolist()
n = len(texts)

labels, confs = [], []
with torch.no_grad():
    for i in range(0, n, 64):
        enc = tok(texts[i:i + 64], padding=True, truncation=True, max_length=32, return_tensors="pt")
        conf, idx = model(**enc).logits.softmax(-1).max(-1)
        labels += [model.config.id2label[int(j)] for j in idx]
        confs += conf.tolist()

g = [gate(t) for t in texts]
emg = [l == "emergency" for l in labels]
A = [t for t, gg in zip(texts, g) if gg == "STRONG"]                                            # SOS
B = [t for t, gg, e in zip(texts, g, emg) if e and gg == "SOFT"]                                # CONFIRM
C = [t for t, gg, e, c in zip(texts, g, emg, confs) if e and gg is None and c >= 0.95]          # CONFIRM (اختياري)
D = [t for t, gg, e in zip(texts, g, emg) if e and gg is None]                                  # CONFIRM (متساهل)

pct = lambda k: f"{k} ({k / n:.2%})"
out = [f"MASSIVE ar-SA train+validation (n={n}), no emergency intent => every trigger below is a false alarm in this proxy",
       f"A  SOS     : gate STRONG                               {pct(len(A))}",
       f"B  CONFIRM : model emergency & gate SOFT               {pct(len(B))}",
       f"C  CONFIRM : model emergency & no gate & conf>=0.95    {pct(len(C))}",
       f"D  CONFIRM : model emergency & no gate (any conf)      {pct(len(D))}",
       f"policy A+B     : {pct(len(A) + len(B))}",
       f"policy A+B+C   : {pct(len(A) + len(B) + len(C))}",
       f"policy A+B+D   : {pct(len(A) + len(B) + len(D))}"]
for name, lst in (("B", B), ("C", C)):
    out.append(f"--- {name} examples (first 12) ---")
    out += [f"  {t}" for t in lst[:12]]
Path("data/derived").mkdir(parents=True, exist_ok=True)
Path("data/derived/sos_policy_check.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
sys.stdout.flush()
os._exit(0)