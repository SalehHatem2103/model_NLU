import json
from pathlib import Path
from collections import defaultdict

ROOT = Path("raw/egyptian-voice-commands/egyptian_voice_commands")

def rows(name):
    out = []
    for i, line in enumerate((ROOT / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        text = r["messages"][1]["content"].strip()
        try:
            label = json.loads(r["messages"][-1]["content"])["function"]
        except Exception:
            label = None
        out.append((i, text, label))
    return out

tr, ev, te = rows("train"), rows("eval"), rows("test")

# 1) تكرار جوه الـ train
seen, drop_train, conflicts = {}, [], []
labels = defaultdict(set)
for i, t, l in tr:
    labels[t].add(l)
for i, t, l in tr:
    if t in seen:
        if len(labels[t]) == 1:
            drop_train.append(i)
    else:
        seen[t] = i
for t, ls in labels.items():
    if len(ls) > 1:
        conflicts.append({"text": t, "labels": sorted(map(str, ls))})

# 2) تداخل eval/test مع الـ train
train_texts = set(seen)
drop_eval = [i for i, t, l in ev if t in train_texts]
drop_test = [i for i, t, l in te if t in train_texts]

index = {
    "source": "Kandil7/egyptian-voice-commands",
    "rule": "exact duplicates only (text stripped); row numbers are 0-based line indices in the original files",
    "drop": {"train": drop_train, "eval": drop_eval, "test": drop_test},
    "label_conflicts_not_dropped": conflicts,
}
Path("data/derived/kandil7_dedup_index.json").write_text(
    json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"train: drop {len(drop_train)} of {len(tr)} | eval: drop {len(drop_eval)} of {len(ev)} | test: drop {len(drop_test)} of {len(te)}")
print("label conflicts:", len(conflicts))