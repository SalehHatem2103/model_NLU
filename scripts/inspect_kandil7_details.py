import json
from pathlib import Path
from collections import Counter

root = Path("raw/egyptian-voice-commands/egyptian_voice_commands")
KW = ["مرافق", "دوا", "جرعة", "ميعاد", "مواعيد", "دكتور", "طبيب", "اسعاف", "إسعاف"]
out = []
for name in ["train", "eval", "test"]:
    rows = [json.loads(l) for l in (root / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    types, meals, names = Counter(), Counter(), Counter()
    out.append(f"\n===== {name} =====")
    for i, r in enumerate(rows):
        user, raw = r["messages"][1]["content"], r["messages"][-1]["content"]
        try:
            call = json.loads(raw)
        except Exception:
            out.append(f"UNPARSED row {i}: user={user!r} assistant={raw!r}")
            continue
        fn, a = call.get("function"), call.get("arguments", {})
        if fn == "emergency":
            types[a.get("type")] += 1
        if fn == "set_alarm":
            meals[(a.get("type"), a.get("meal"))] += 1
        if fn == "call_contact":
            names[a.get("contact_name")] += 1
        if any(k in user for k in KW):
            out.append(f"KW row {i}: {user} -> {raw}")
    out.append(f"emergency types: {dict(types)}")
    out.append(f"set_alarm (type, meal): {dict(meals)}")
    out.append(f"call_contact top names: {names.most_common(15)}")

Path("data/derived/kandil7_details.txt").write_text("\n".join(out), encoding="utf-8")
print("done")