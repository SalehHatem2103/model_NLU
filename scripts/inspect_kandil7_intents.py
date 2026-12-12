import json
from pathlib import Path
from collections import Counter

root = Path("raw/egyptian-voice-commands/egyptian_voice_commands")
KEYWORDS = ["مرافق", "دوا", "جرعة", "ميعاد", "مواعيد", "دكتور", "طبيب", "اسعاف", "إسعاف"]

for name in ["train", "eval", "test"]:
    rows = [json.loads(l) for l in (root / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    funcs, args, kw, bad = Counter(), Counter(), Counter(), 0
    for r in rows:
        user = r["messages"][1]["content"]
        try:
            call = json.loads(r["messages"][-1]["content"])
        except Exception:
            bad += 1
            continue
        fn = call.get("function")
        funcs[fn] += 1
        args[(fn, tuple(sorted(call.get("arguments", {}).keys())))] += 1
        for k in KEYWORDS:
            if k in user:
                kw[k] += 1
    print(f"\n== {name}: {len(rows)} rows, unparsed: {bad}")
    print("functions:", dict(funcs))
    print("arguments:", dict(args))
    print("keywords in user text:", dict(kw))

print("\n--- README ---")
print(Path("raw/egyptian-voice-commands/README.md").read_text(encoding="utf-8"))