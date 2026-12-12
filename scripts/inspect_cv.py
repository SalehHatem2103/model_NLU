from pathlib import Path
import pandas as pd

root = Path("raw/cv-corpus-27.0-2026-09-11")
files = [p for p in root.rglob("*") if p.is_file()]
print("إجمالي الملفات:", len(files))

for p in sorted(root.rglob("*")):
    if p.is_dir() and len(p.relative_to(root).parts) <= 3:
        print("DIR ", p.relative_to(root))

for f in sorted(root.rglob("*.tsv")):
    df = pd.read_csv(f, sep="\t", quoting=3, low_memory=False)
    print(f"\n== {f.relative_to(root)} | {len(df)} rows")
    print("columns:", list(df.columns))
    if "sentence" in df.columns:
        print(df["sentence"].head(5).to_string())   # عمدًا بدون client_id

print("\nعدد ملفات mp3:", sum(1 for p in files if p.suffix == ".mp3"))