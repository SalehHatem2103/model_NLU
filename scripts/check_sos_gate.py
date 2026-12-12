import json
from pathlib import Path
import pandas as pd
from sos_gate import gate

out = []
ROOT = Path("raw/massive_ar/ar-SA")
texts = []
for split in ("train", "validation"):            # الـ test مقفول
    texts += pd.read_parquet(ROOT / split / "0000.parquet")["utt"].astype(str).str.strip().tolist()
res = [(t, gate(t)) for t in texts]
s = [t for t, g in res if g == "STRONG"]
f = [t for t, g in res if g == "SOFT"]
out.append(f"MASSIVE train+validation (n={len(texts)}), no emergency intent: STRONG={len(s)} ({len(s)/len(texts):.2%}) SOFT={len(f)} ({len(f)/len(texts):.2%})")
out.append("--- STRONG hits ---"); out += [f"  {t}" for t in s[:25]]
out.append("--- SOFT hits (first 25) ---"); out += [f"  {t}" for t in f[:25]]

K = Path("raw/egyptian-voice-commands/egyptian_voice_commands")
emg, others = [], []
for name in ("train", "eval"):
    for line in (K / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        try:
            call = json.loads(r["messages"][-1]["content"])
        except Exception:
            continue
        item = (r["messages"][1]["content"].strip(), call.get("arguments", {}).get("type"))
        (emg if call.get("function") == "emergency" else others).append(item)
g = [(t, y, gate(t)) for t, y in emg]
out.append(f"\nKandil7 emergency (train+eval, n={len(emg)}): STRONG={sum(x[2]=='STRONG' for x in g)} SOFT={sum(x[2]=='SOFT' for x in g)} none={sum(x[2] is None for x in g)}")
out.append("--- not caught ---"); out += [f"  [{y}] {t}" for t, y, gg in g if gg is None]
fp = [(t, gate(t)) for t, _ in others if gate(t)]
out.append(f"\nKandil7 NON-emergency (train+eval, n={len(others)}): gate fired on {len(fp)}")
out += [f"  [{gg}] {t}" for t, gg in fp]
out.append("NOTE: patterns written after reading examples from these same splits, so numbers are optimistic. Kandil7/MASSIVE test splits untouched.")

Path("data/derived/sos_gate_check.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))