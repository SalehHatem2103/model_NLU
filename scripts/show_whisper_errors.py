import json, re
import jiwer
from pathlib import Path

AR_DIAC = re.compile(r"[\u064B-\u0652\u0670\u0640]")
def norm(s):
    s = AR_DIAC.sub("", str(s)).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

rows = [json.loads(l) for l in open("data/derived/whisper_sawtarabi_test_preds.jsonl", encoding="utf-8")]
egy = [r for r in rows if r["dialect"] == "EGY"]
for r in egy:
    r["wer"] = jiwer.wer(norm(r["ref"]), norm(r["hyp"]))
egy.sort(key=lambda r: r["wer"])

out = []
for title, items in (("أفضل 5", egy[:5]), ("وسط 8", egy[len(egy)//2 - 4: len(egy)//2 + 4]), ("أسوأ 5", egy[-5:])):
    out.append(f"=== {title} ===")
    for r in items:
        out.append(f"WER={r['wer']:.2f}\n  REF: {r['ref']}\n  HYP: {r['hyp']}")
Path("data/derived/egy_errors.txt").write_text("\n".join(out), encoding="utf-8")
print("done")