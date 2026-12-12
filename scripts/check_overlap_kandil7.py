import json
from pathlib import Path

ROOT = Path("raw/egyptian-voice-commands/egyptian_voice_commands")

def texts(name):
    out = []
    for line in (ROOT / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line)["messages"][1]["content"].strip())
    return out

tr, ev, te = texts("train"), texts("eval"), texts("test")
s_tr = set(tr)
lines = [
    f"train: {len(tr)} rows, {len(s_tr)} unique",
    f"test rows whose exact text appears in train: {sum(t in s_tr for t in te)} / {len(te)}",
    f"eval rows whose exact text appears in train: {sum(t in s_tr for t in ev)} / {len(ev)}",
    f"test rows whose exact text appears in eval: {sum(t in set(ev) for t in te)} / {len(te)}",
]
Path("data/derived/overlap_kandil7.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))