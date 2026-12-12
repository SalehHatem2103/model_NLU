import re
import pandas as pd
import jiwer
from pathlib import Path

df = pd.read_csv("data/derived/cv_test_preds_whisper-small.csv", keep_default_na=False)

DIAC = re.compile(r"[\u064B-\u0652\u0670\u0640]")
def basic(s):
    s = DIAC.sub("", str(s)).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})
def ext(s):
    return basic(s).translate(MAP)

keep = [i for i, r in enumerate(df.ref) if basic(r)]
out = [f"n={len(df)} | refs empty after normalization (excluded): {len(df) - len(keep)}"]

for name, fn in (("basic", basic), ("extended (alef/ya/ta-marbuta)", ext)):
    R = [fn(df.ref[i]) for i in keep]
    H = [fn(df.hyp[i]) for i in keep]
    out.append(f"{name}: WER={jiwer.wer(R, H):.3f} CER={jiwer.cer(R, H):.3f}")

R = [basic(df.ref[i]) for i in keep]
H = [basic(df.hyp[i]) for i in keep]
per = [jiwer.wer(r, h) for r, h in zip(R, H)]
n = len(per)
out.append(f"utterances with WER=0: {sum(p == 0 for p in per) / n:.1%} | WER>0.5: {sum(p > 0.5 for p in per) / n:.1%} | WER>1: {sum(p > 1 for p in per) / n:.1%}")
out.append(f"empty hypotheses: {sum(not h for h in H)} | hyps with digits: {sum(bool(re.search(r'[0-9٠-٩]', df.hyp[i])) for i in keep)}")
out.append(f"possible repetition (hyp words > 3x ref words and > 10): {sum(len(h.split()) > 3 * max(1, len(r.split())) and len(h.split()) > 10 for r, h in zip(R, H))}")

for label, lo, hi in (("ref 1-4 words", 1, 4), ("ref 5-8 words", 5, 8), ("ref 9+ words", 9, 999)):
    idx = [k for k, r in enumerate(R) if lo <= len(r.split()) <= hi]
    out.append(f"{label} (n={len(idx)}): WER={jiwer.wer([R[k] for k in idx], [H[k] for k in idx]):.3f}")

Path("data/derived/cv_whisper_small_analysis.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))