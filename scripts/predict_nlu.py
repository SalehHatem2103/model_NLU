import os
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
import sys, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

P = "models/kandil7_marbert"
tok = AutoTokenizer.from_pretrained(P)
model = AutoModelForSequenceClassification.from_pretrained(P).eval()
texts = sys.argv[1:] or ["اتصل بماما", "الحقني", "افتح اليوتيوب"]
enc = tok(texts, padding=True, truncation=True, max_length=32, return_tensors="pt")
with torch.no_grad():
    probs = model(**enc).logits.softmax(-1)
for t, p in zip(texts, probs):
    i = int(p.argmax())
    print(f"{t} -> {model.config.id2label[i]} ({p[i]:.2f})")
sys.stdout.flush()
os._exit(0)