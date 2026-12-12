import csv, zipfile
from pathlib import Path

CV = Path("raw/cv-corpus-27.0-2026-09-11/ar")
out = Path("data/derived/cv_test_only.zip")
out.parent.mkdir(parents=True, exist_ok=True)

rows = []
with open(CV / "test.tsv", encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
        rows.append((r["path"], r["sentence"]))
print("test rows:", len(rows))

with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
    tsv = "path\tsentence\n" + "\n".join(f"{p}\t{s.replace(chr(9), ' ')}" for p, s in rows)
    z.writestr("test_min.tsv", tsv)
    for p, _ in rows:
        z.write(CV / "clips" / p, f"clips/{p}")
print("done:", out, f"{out.stat().st_size / 1e9:.2f} GB")