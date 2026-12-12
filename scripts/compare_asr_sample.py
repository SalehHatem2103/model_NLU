import re, sys
import numpy as np, pandas as pd, jiwer

big = pd.read_csv("data/derived/cv_sample_preds_large-v3.csv", keep_default_na=False)
small = pd.read_csv("data/derived/cv_test_preds_whisper-small.csv", keep_default_na=False).iloc[big["idx"].tolist()].reset_index(drop=True)
assert small["ref"].tolist() == big["ref"].tolist(), "indices mismatch"

DIAC = re.compile(r"[\u064B-\u0652\u0670\u0640]")
def norm(s):
    s = DIAC.sub("", str(s)).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

R = [norm(x) for x in big["ref"]]
out = [f"n={len(R)}"]
for name, df in (("whisper-small", small), ("whisper-large-v3", big)):
    H = [norm(x) for x in df["hyp"]]
    per = [jiwer.wer(r, h) for r, h in zip(R, H)]
    line = f"{name}: WER={jiwer.wer(R, H):.3f} CER={jiwer.cer(R, H):.3f} | perfect={np.mean([p == 0 for p in per]):.1%} WER>0.5={np.mean([p > 0.5 for p in per]):.1%}"
    out.append(line)
    for lab, lo, hi in (("1-4 words", 1, 4), ("5-8 words", 5, 8), ("9+ words", 9, 999)):
        k = [i for i, r in enumerate(R) if lo <= len(r.split()) <= hi]
        out.append(f"   {lab} (n={len(k)}): WER={jiwer.wer([R[i] for i in k], [H[i] for i in k]):.3f}")
print("\n".join(out))
sys.stdout.flush()