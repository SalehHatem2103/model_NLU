import argparse, json
from collections import Counter
from pathlib import Path
from route_command import rule_route

ap = argparse.ArgumentParser()
ap.add_argument("--test", action="store_true", help="include the test split (look at it once, after rules are frozen)")
args = ap.parse_args()

ROOT = Path("raw/egyptian-voice-commands/egyptian_voice_commands")
splits = ["train", "eval"] + (["test"] if args.test else [])
out = []
for name in splits:
    fired, total = [], 0
    for line in (ROOT / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        text = r["messages"][1]["content"].strip()
        try:
            gold = json.loads(r["messages"][-1]["content"])["function"]
        except Exception:
            gold = "<unparsed>"
        total += 1
        res = rule_route(text)
        if res:
            fired.append((text, gold, res[0], res[1]))
    out.append(f"\n===== {name}: {len(fired)} rule activations / {total} =====")
    out.append("by gold label: " + str(dict(Counter(g for _, g, _, _ in fired))))
    for t, g, i, rule in fired:
        out.append(f"  [{i} / {rule}] gold={g} | {t}")

Path("data/derived/rules_check_kandil7.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))