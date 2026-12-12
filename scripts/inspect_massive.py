import json
from pathlib import Path
from collections import Counter
import pandas as pd

root = Path("raw/massive_ar")
out = []

files = [p for p in sorted(root.rglob("*")) if p.is_file() and ".cache" not in p.parts]
out.append("الملفات:")
for p in files:
    out.append(f"  {p.relative_to(root)}  {p.stat().st_size/1e6:.2f} MB")

for f in files:
    if "ar-SA" not in str(f) or f.suffix not in (".parquet", ".jsonl", ".json"):
        continue
    df = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_json(f, lines=True)
    out.append(f"\n== {f.relative_to(root)} | {len(df)} rows")
    out.append(f"columns: {list(df.columns)}")
    if "partition" in df.columns:
        out.append(f"partition: {dict(Counter(df['partition']))}")
    if "locale" in df.columns:
        out.append(f"locale: {dict(Counter(df['locale']))}")
    for col in ("scenario", "intent"):
        if col in df.columns:
            out.append(f"{col} ({df[col].nunique()}): {dict(Counter(df[col]).most_common())}")
    cols = [c for c in ("id", "partition", "scenario", "intent", "utt") if c in df.columns]
    out.append(df[cols].head(8).to_string())
    # أمثلة من intents مهمة لينا (لو الأسماء نصية)
    if "intent" in df.columns and df["intent"].dtype == object:
        for it in ("calendar_query", "alarm_set", "calendar_set", "datetime_query", "lists_query"):
            sub = df[df["intent"] == it]
            if len(sub):
                out.append(f"\n-- {it} ({len(sub)}) --")
                out.append(sub[["utt"]].head(5).to_string())

readme = root / "README.md"
if readme.exists():
    out.append("\n--- README (أول 80 سطر) ---")
    out.extend(readme.read_text(encoding="utf-8").splitlines()[:80])

Path("data/derived/massive_report.txt").write_text("\n".join(out), encoding="utf-8")
print("done")