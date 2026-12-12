import os
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

import io, json, re, sys, time
from collections import defaultdict
from pathlib import Path
import pandas as pd
import soundfile as sf
import librosa
import jiwer
import torch
from transformers import pipeline

MODEL = "openai/whisper-small"
df = pd.read_parquet("raw/sawtarabi/data/test.parquet")
print("rows:", len(df), "| audio sample:", {k: (type(v).__name__) for k, v in df.iloc[0]["audio"].items()}, flush=True)

AR_DIAC = re.compile(r"[\u064B-\u0652\u0670\u0640]")
def norm(s):
    s = AR_DIAC.sub("", str(s)).lower()
    s = re.sub(r"[^\w\s]", " ", s)           # الترقيم
    return re.sub(r"\s+", " ", s).strip()

def decode(a):
    try:
        wav, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
    except Exception:
        wav, sr = librosa.load(io.BytesIO(a["bytes"]), sr=None)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    return wav

asr = pipeline("automatic-speech-recognition", model=MODEL,
               device=0 if torch.cuda.is_available() else -1, dtype=torch.float32)
gen = {"language": "arabic", "task": "transcribe"}

refs, hyps, rows = [], [], []
t0 = time.time()
for i, r in df.iterrows():
    wav = decode(r["audio"])
    hyp = asr({"raw": wav, "sampling_rate": 16000}, generate_kwargs=gen)["text"]
    ref = r["text_not_diacritized"]
    rows.append({"id": r["id"], "dialect": r["dialect"], "ref": ref, "hyp": hyp, "sec": len(wav) / 16000})
    if (i + 1) % 25 == 0:
        print(f"  {i + 1}/{len(df)} ({time.time() - t0:.0f}s)", flush=True)

Path("data/derived").mkdir(parents=True, exist_ok=True)
with open("data/derived/whisper_sawtarabi_test_preds.jsonl", "w", encoding="utf-8") as f:
    for x in rows:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")

def scores(items):
    R = [norm(x["ref"]) for x in items]
    H = [norm(x["hyp"]) for x in items]
    return jiwer.wer(R, H), jiwer.cer(R, H)

lines = [f"{MODEL} on SawtArabi test (no training; normalization: strip diacritics/punctuation, lowercase; forced language=arabic)",
         f"total audio: {sum(x['sec'] for x in rows) / 60:.1f} min"]
w, c = scores(rows)
lines.append(f"ALL (n={len(rows)}): WER={w:.3f} CER={c:.3f}")
by = defaultdict(list)
for x in rows:
    by[x["dialect"]].append(x)
for d, items in sorted(by.items()):
    w, c = scores(items)
    lines.append(f"{d} (n={len(items)}): WER={w:.3f} CER={c:.3f}")
Path("data/derived/whisper_sawtarabi_test.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines), flush=True)
sys.stdout.flush()
os._exit(0)