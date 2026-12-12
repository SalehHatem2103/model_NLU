import json, hashlib
from pathlib import Path
from collections import Counter
import pandas as pd

RAW = Path("raw")

def tree(root, limit=30):
    files = [p for p in sorted(root.rglob("*"))
             if p.is_file() and ".cache" not in p.parts and "clips" not in p.parts]
    print(f"\n##### {root} ({len(files)} files, بدون clips)")
    for p in files[:limit]:
        print(f"  {p.relative_to(root)}  {p.stat().st_size/1e6:.2f} MB")

# ---------- 1) Kandil7 ----------
root = RAW / "egyptian-voice-commands"
tree(root)
for f in sorted(root.rglob("*.jsonl")):
    rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    sha = hashlib.sha256(f.read_bytes()).hexdigest()[:12]
    print(f"\n== {f.relative_to(root)} | {len(rows)} rows | sha256:{sha}")
    print("keys:", sorted(rows[0].keys()))
    for r in rows[:2]:
        print("sample:", json.dumps(r, ensure_ascii=False)[:600])

# ---------- 2) SawtArabi ----------
root = RAW / "sawtarabi"
tree(root)
for f in sorted(list(root.rglob("*.parquet")) + list(root.rglob("*.jsonl")) + list(root.rglob("*.csv"))):
    if ".cache" in f.parts:
        continue
    df = pd.read_parquet(f) if f.suffix == ".parquet" else \
         pd.read_json(f, lines=True) if f.suffix == ".jsonl" else pd.read_csv(f)
    print(f"\n== {f.relative_to(root)} | {len(df)} rows")
    print("columns:", {c: str(t) for c, t in df.dtypes.items()})
    show = df.drop(columns=[c for c in df.columns if "audio" in c.lower()], errors="ignore")
    print(show.head(3).to_string())
    for c in show.columns:
        if any(k in c.lower() for k in ("dialect", "gender", "split", "speaker")):
            print(f"{c}:", dict(Counter(show[c]).most_common(10)))

# ---------- 3) Common Voice ----------
root = RAW / "common_voice_ar_27"
tree(root)
for f in sorted(root.rglob("*.tsv")):
    df = pd.read_csv(f, sep="\t", quoting=3, low_memory=False)
    print(f"\n== {f.relative_to(root)} | {len(df)} rows")
    print("columns:", list(df.columns))
    cols = [c for c in df.columns if c in ("sentence", "up_votes", "down_votes", "locale")]
    print(df[cols].head(3).to_string())   # عمدًا بدون client_id
clips = next(root.rglob("clips"), None)
if clips:
    print("\nعدد ملفات clips:", sum(1 for _ in clips.iterdir()))