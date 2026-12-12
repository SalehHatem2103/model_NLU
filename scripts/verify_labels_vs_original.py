import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
from sklearn.metrics import f1_score

NEW, ORIG, DER = Path("experiments/dataset_audit/leakage_free_splits"), Path("raw/massive_ar/ar-SA"), Path("data/derived")
meta = pq.read_schema(ORIG / "train" / "0000.parquet").metadata or {}
NAMES = json.loads(meta[b"huggingface"].decode())["info"]["features"]["intent"]["names"]
CAL = {n: NAMES.index(n) for n in ("calendar_query", "calendar_set", "calendar_remove")}
norm = lambda s: re.sub(r"\s+", " ", str(s).strip().lower())

new = {s: pd.read_parquet(NEW / f"{s}.parquet") for s in ("train", "validation", "test")}
out = ["new split columns: " + str(list(new["train"].columns))]
tcol = next(c for c in ("utt", "text", "utterance") if c in new["train"].columns)
lcol = next(c for c in ("intent", "label", "intent_id") if c in new["train"].columns)

def ids(series):
    if series.dtype == object:
        return series.map({n: i for i, n in enumerate(NAMES)}).to_numpy()
    return series.to_numpy().astype(int)

orig = defaultdict(set)
oc = Counter()
for sp, key in (("train", "train"), ("validation", "validation"), ("test", "test")):
    d = pd.read_parquet(ORIG / sp / "0000.parquet")
    for t, i in zip(d["utt"], d["intent"]):
        orig[norm(t)].add(int(i))
    for i in d["intent"]:
        oc[(key, int(i))] += 1

for s, df in new.items():
    y = ids(df[lcol])
    mism, found, ex = 0, 0, []
    for t, yi in zip(df[tcol], y):
        o = orig.get(norm(t))
        if o is None:
            continue
        found += 1
        if int(yi) not in o:
            mism += 1
            if len(ex) < 4 and int(yi) in CAL.values():
                ex.append((t, NAMES[int(yi)], [NAMES[k] for k in o]))
    out.append(f"{s}: n={len(df)} | text found in original={found} | label NOT among original labels for that text={mism} ({mism / max(found, 1):.1%})")
    out.append("   new-split counts of calendar intents: " + ", ".join(f"{n}={int((y == i).sum())}" for n, i in CAL.items()))
    for e in ex:
        out.append(f"   mismatch example: {e}")

yv = ids(new["validation"][lcol])
for tag in ("massive_exp_A_reproduced_seed0", "massive_exp_A_reproduced_seed1", "massive_exp_A_reproduced_seed2",
            "massive_exp_B_lr2e5_epochs10_seed0"):
    f = DER / f"{tag}_val_logits.npy"
    if not f.exists():
        out.append(f"{tag}: logits file missing")
        continue
    L = np.load(f)
    if len(L) != len(yv):
        out.append(f"{tag}: length mismatch logits={len(L)} vs val={len(yv)}")
        continue
    p = L.argmax(1)
    f1 = f1_score(yv, p, labels=list(CAL.values()), average=None, zero_division=0)
    out.append(f"{tag}: val acc={(p == yv).mean():.3f} | calendar F1 query/set/remove = " + " / ".join(f"{x:.2f}" for x in f1))

Path("experiments/dataset_audit/verify_labels_report.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
sys.stdout.flush()