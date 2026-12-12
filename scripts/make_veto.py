import os
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
import json, sys
from collections import Counter
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

K = Path("raw/egyptian-voice-commands/egyptian_voice_commands")
TARGET = {"call_contact", "send_whatsapp", "send_voice_message", "emergency"}
THRESH = 0.02                                   # ثابت من الأول

texts = set()
for name in ("train", "eval"):                  # الـ test مقفول
    for line in (K / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        try:
            f = json.loads(r["messages"][-1]["content"])["function"]
        except Exception:
            continue
        if f in TARGET:
            texts.add(r["messages"][1]["content"].strip())
texts = sorted(texts)

P = "models/massive_marbert_e8"
tok = AutoTokenizer.from_pretrained(P)
m = AutoModelForSequenceClassification.from_pretrained(P).eval()
labels = []
with torch.no_grad():
    for i in range(0, len(texts), 64):
        enc = tok(texts[i:i + 64], padding=True, truncation=True, max_length=48, return_tensors="pt")
        labels += [m.config.id2label[int(j)] for j in m(**enc).logits.argmax(-1)]

cnt, n = Counter(labels), len(texts)
veto = sorted(l for l in m.config.label2id if not l.startswith("calendar_") and cnt[l] / n < THRESH)
Path("data/derived").mkdir(parents=True, exist_ok=True)
Path("data/derived/veto_labels.json").write_text(json.dumps(
    {"rule": f"MASSIVE labels predicted for <{THRESH:.0%} of Kandil7 train+eval call/send/emergency commands",
     "n_commands": n, "counts": dict(cnt.most_common()), "veto": veto}, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"n={n} unique commands | MASSIVE labels they fall on: {dict(cnt.most_common(12))}")
print(f"veto set ({len(veto)} labels): {veto}")
sys.stdout.flush()
os._exit(0)