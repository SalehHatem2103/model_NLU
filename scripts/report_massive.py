import argparse, sys, os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ap = argparse.ArgumentParser()
ap.add_argument("--tags", nargs="+", required=True)
ap.add_argument("--test", action="store_true", help="include test (do this once, after the decision)")
args = ap.parse_args()

ROOT = Path("raw/massive_ar/ar-SA")
Y = {"val": pd.read_parquet(ROOT / "validation" / "0000.parquet")["intent"].astype(int).to_numpy(),
     "test": pd.read_parquet(ROOT / "test" / "0000.parquet")["intent"].astype(int).to_numpy()}

def sm(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)

out = []
for s in ["val"] + (["test"] if args.test else []):
    probs, rows = [], []
    for tag in args.tags:
        for f in sorted(Path("data/derived").glob(f"massive_{tag}_seed*_{s}_logits.npy")):
            l = np.load(f)
            probs.append(sm(l))
            p = l.argmax(1)
            rows.append((f.name, accuracy_score(Y[s], p), f1_score(Y[s], p, average="macro")))
    out.append(f"== {s} ({len(Y[s])}) ==")
    for name, a, f1 in rows:
        out.append(f"  {name}: acc={a:.4f} macro-F1={f1:.4f}")
    if rows:
        out.append(f"  mean of seeds: acc={np.mean([r[1] for r in rows]):.4f} macro-F1={np.mean([r[2] for r in rows]):.4f}")
        pe = np.mean(probs, 0).argmax(1)
        out.append(f"  ENSEMBLE ({len(probs)} models): acc={accuracy_score(Y[s], pe):.4f} macro-F1={f1_score(Y[s], pe, average='macro'):.4f}")
print("\n".join(out))
sys.stdout.flush()
os._exit(0)