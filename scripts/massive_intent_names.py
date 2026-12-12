import json
import pyarrow.parquet as pq
import pandas as pd
from pathlib import Path

p = "raw/massive_ar/ar-SA/train/0000.parquet"
meta = pq.read_schema(p).metadata or {}
hf = json.loads(meta[b"huggingface"].decode()) if b"huggingface" in meta else {}
names = hf.get("info", {}).get("features", {}).get("intent", {}).get("names")

out = []
if names:
    out.append(str({i: n for i, n in enumerate(names)}))
else:
    out.append(f"NO NAMES. metadata keys: {list(meta.keys())}")

df = pd.read_parquet(p)
for i in (32, 50, 30, 48, 0):
    nm = names[i] if names else "?"
    out.append(f"\n-- intent {i}: {nm} --")
    out.append(df[df.intent == i]["utt"].head(8).to_string())

Path("data/derived/massive_intents.txt").write_text("\n".join(out), encoding="utf-8")
print("done")