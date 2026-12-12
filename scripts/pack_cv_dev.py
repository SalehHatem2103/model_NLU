import csv, zipfile
import numpy as np
from pathlib import Path

CV = Path("raw/cv-corpus-27.0-2026-09-11/ar")
rows = []
with open(CV / "dev.tsv", encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
        rows.append((r["path"], r["sentence"]))
idx = sorted(np.random.RandomState(0).choice(len(rows), 500, replace=False).tolist())
out = Path("data/derived/cv_dev500.zip")
with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
    z.writestr("dev_min.tsv", "path\tsentence\n" + "\n".join(f"{rows[i][0]}\t{rows[i][1].replace(chr(9), ' ')}" for i in idx))
    for i in idx:
        z.write(CV / "clips" / rows[i][0], f"clips/{rows[i][0]}")
print(len(rows), "dev rows | packed 500 |", f"{out.stat().st_size / 1e6:.0f} MB")