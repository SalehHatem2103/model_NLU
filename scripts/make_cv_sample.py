import json, re
import numpy as np, pandas as pd, jiwer
from pathlib import Path

df = pd.read_csv("data/derived/cv_test_preds_whisper-small.csv", keep_default_na=False)
idx = sorted(np.random.RandomState(0).choice(len(df), 1000, replace=False).tolist())
Path("data/derived/cv_sample_idx.json").write_text(json.dumps(idx))
print("first 5 idx:", idx[:5])

DIAC = re.compile(r"[\u064B-\u0652\u0670\u0640]")
def norm(s):
    s = DIAC.sub("", str(s)).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

sub = df.iloc[idx]
R, H = [norm(x) for x in sub.ref], [norm(x) for x in sub.hyp]
print(f"whisper-small on 1000-sample: WER={jiwer.wer(R, H):.3f} CER={jiwer.cer(R, H):.3f}")