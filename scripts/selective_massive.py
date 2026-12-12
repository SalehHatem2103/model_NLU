import os
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

ap = argparse.ArgumentParser()
ap.add_argument("--test", action="store_true", help="apply the chosen threshold to test (once)")
args = ap.parse_args()

P = "models/massive_marbert_e8"
ROOT = Path("raw/massive_ar/ar-SA")
meta = pq.read_schema(ROOT / "train" / "0000.parquet").metadata or {}
NAMES = json.loads(meta[b"huggingface"].decode())["info"]["features"]["intent"]["names"]
CAL = {i for i, n in enumerate(NAMES) if n in ("calendar_query", "calendar_set", "calendar_remove")}
tok = AutoTokenizer.from_pretrained(P)
model = AutoModelForSequenceClassification.from_pretrained(P).eval()
dev = "cuda" if torch.cuda.is_available() else "cpu"
model.to(dev)

def infer(split):
    df = pd.read_parquet(ROOT / split / "0000.parquet")
    texts, gold = df["utt"].astype(str).str.strip().tolist(), df["intent"].astype(int).to_numpy()
    pred, conf = [], []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            enc = tok(texts[i:i + 64], padding=True, truncation=True, max_length=48, return_tensors="pt").to(dev)
            c, p = model(**enc).logits.softmax(-1).max(-1)
            pred += p.cpu().tolist(); conf += c.cpu().tolist()
    return gold, np.array(pred), np.array(conf)

def table(gold, pred, conf, ths):
    g_cal = np.isin(gold, list(CAL)); p_cal = np.isin(pred, list(CAL))
    rows = []
    for t in ths:
        acc_mask = p_cal & (conf >= t)
        n_acc = int(acc_mask.sum())
        correct = int((acc_mask & (pred == gold)).sum())
        prec = correct / n_acc if n_acc else float("nan")
        rec = correct / int(g_cal.sum())
        ft = int((acc_mask & ~g_cal).sum()) / int((~g_cal).sum())
        rows.append((t, n_acc, prec, rec, ft))
    return rows

ths = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
out = []
g, p, c = infer("validation")
out.append(f"VALIDATION n={len(g)}, calendar gold n={int(np.isin(g, list(CAL)).sum())}")
out.append("t | accepted | precision(of accepted) | recall(of calendar commands) | false-trigger(non-calendar)")
rows = table(g, p, c, ths)
for t, n, pr, rc, ft in rows:
    out.append(f"{t:.2f} | {n} | {pr:.3f} | {rc:.3f} | {ft:.3%}")
ok = [r for r in rows if r[2] >= 0.90 and r[3] >= 0.50]
chosen = ok[0][0] if ok else None
out.append(f"CHOSEN threshold (precision>=0.90 and recall>=0.50, lowest): {chosen}")

if args.test and chosen is not None:
    gt, pt, ct = infer("test")
    t, n, pr, rc, ft = table(gt, pt, ct, [chosen])[0]
    out.append(f"\nTEST (second look at test; threshold chosen on validation) t={t}: accepted={n} precision={pr:.3f} recall={rc:.3f} false-trigger={ft:.3%}")
Path("data/derived/selective_massive.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
sys.stdout.flush()
os._exit(0)