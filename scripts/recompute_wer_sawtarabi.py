import json, re
from collections import defaultdict
from pathlib import Path
import jiwer

DIAC = re.compile(r"[\u064B-\u0652\u0670\u0640]")

def norm_basic(s):                      # نفس اللي استخدمناه قبل كده
    s = DIAC.sub("", str(s)).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

MAP = str.maketrans({"ء": "ق", "چ": "ج", "ڤ": "ف", "ڟ": "ظ",
                     "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})
def norm_ext(s):                        # موسّع: إملاء SawtArabi الصوتي + توحيد الألف والياء والتاء المربوطة
    return norm_basic(s).translate(MAP)

rows = [json.loads(l) for l in open("data/derived/whisper_sawtarabi_test_preds.jsonl", encoding="utf-8")]
by = defaultdict(list)
for r in rows:
    by[r["dialect"]].append(r)

lines = ["WER recomputed from saved whisper-small predictions (no re-run). basic = diacritics/punctuation only; extended = + SawtArabi phonetic letters (ء->ق, چ->ج, ڤ->ف, ڟ->ظ) and alef/ya/ta-marbuta unification.",
         "NOTE: extended rules were chosen after reading EGY test examples; report both numbers. ENG excluded (language forced to Arabic)."]
for d in ("MSA", "EGY", "CS_EGY_ENG"):
    items = by[d]
    for name, fn in (("basic", norm_basic), ("extended", norm_ext)):
        R = [fn(x["ref"]) for x in items]
        H = [fn(x["hyp"]) for x in items]
        lines.append(f"{d} (n={len(items)}) {name}: WER={jiwer.wer(R, H):.3f} CER={jiwer.cer(R, H):.3f}")
Path("data/derived/whisper_sawtarabi_test_normalized.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))