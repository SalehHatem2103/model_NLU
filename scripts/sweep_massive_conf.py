import os
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
import json, sys
from pathlib import Path
import pandas as pd, pyarrow.parquet as pq
from nlu_router import _predict, MASSIVE

ROOT = Path("raw/massive_ar/ar-SA")
meta = pq.read_schema(ROOT / "train" / "0000.parquet").metadata or {}
NAMES = json.loads(meta[b"huggingface"].decode())["info"]["features"]["intent"]["names"]
df = pd.read_parquet(ROOT / "validation" / "0000.parquet")
rows = []
for u, i in zip(df["utt"].astype(str).str.strip(), df["intent"]):
    lab, c = _predict(MASSIVE, u, 48)
    rows.append((NAMES[int(i)], lab, c))
cal = [r for r in rows if r[0].startswith("calendar_")]
oth = [r for r in rows if not r[0].startswith("calendar_")]
out = [f"MASSIVE validation: calendar gold n={len(cal)}, other n={len(oth)} (model only, no rules)"]
for t in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
    ok = sum(g == p and c >= t for g, p, c in cal)
    fp = sum(p.startswith("calendar_") and c >= t for g, p, c in oth)
    out.append(f"t={t}: calendar correct kept {ok}/{len(cal)} | non-calendar still routed to a calendar intent {fp}/{len(oth)}")
Path("data/derived/massive_conf_sweep.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
sys.stdout.flush()
os._exit(0)