import json
from pathlib import Path
from collections import Counter
import numpy as np, pandas as pd, pyarrow.parquet as pq
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path("raw/massive_ar/ar-SA")
meta = pq.read_schema(ROOT / "train" / "0000.parquet").metadata or {}
NAMES = json.loads(meta[b"huggingface"].decode())["info"]["features"]["intent"]["names"]
y = pd.read_parquet(ROOT / "validation" / "0000.parquet")["intent"].astype(int).tolist()
L = list(range(len(NAMES)))

P, R, F, S = [], [], [], None
preds0 = None
for s in range(3):
    p = json.loads(Path(f"data/derived/massive_preds_seed{s}.json").read_text())["validation"]["pred"]
    if s == 0:
        preds0 = p
    pr, rc, f1, S = precision_recall_fscore_support(y, p, labels=L, zero_division=0)
    P.append(pr); R.append(rc); F.append(f1)
P, R, F = np.mean(P, 0), np.mean(R, 0), np.mean(F, 0)

out = ["VALIDATION per-intent (mean of 3 seeds): precision / recall / F1 / support"]
for nm in ("calendar_query", "calendar_set", "calendar_remove"):
    i = NAMES.index(nm)
    out.append(f"  {nm}: P={P[i]:.2f} R={R[i]:.2f} F1={F[i]:.2f} n={int(S[i])}")
out.append("--- 10 weakest intents by F1 ---")
for i in np.argsort(F)[:10]:
    out.append(f"  {NAMES[i]}: P={P[i]:.2f} R={R[i]:.2f} F1={F[i]:.2f} n={int(S[i])}")
cq = NAMES.index("calendar_query")
conf = Counter(NAMES[p] for g, p in zip(y, preds0) if g == cq)
out.append("--- gold calendar_query predicted as (seed 0): " + str(conf.most_common(6)))
Path("data/derived/massive_per_intent_val.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))