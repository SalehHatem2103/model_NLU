import json
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
from route_command import rule_route

ROOT = Path("raw/massive_ar/ar-SA")
meta = pq.read_schema(ROOT / "train" / "0000.parquet").metadata or {}
names = json.loads(meta[b"huggingface"].decode())["info"]["features"]["intent"]["names"]

out = []
for split in ("train", "validation"):
    df = pd.read_parquet(ROOT / split / "0000.parquet")
    df["name"] = [names[i] for i in df["intent"]]
    tot = Counter(df["name"])
    fired = defaultdict(list)
    missed_cal = []
    for utt, nm in zip(df["utt"].astype(str), df["name"]):
        r = rule_route(utt)
        if r:
            fired[(nm, r[0])].append(utt)
        elif nm == "calendar_query":
            missed_cal.append(utt)
    total_fired = sum(len(v) for v in fired.values())
    out.append(f"\n===== MASSIVE {split}: {total_fired} rule activations / {len(df)} =====")
    for (nm, sanad), utts in sorted(fired.items(), key=lambda kv: -len(kv[1])):
        out.append(f"{nm} -> {sanad}: {len(utts)} (of {tot[nm]} sentences with this gold intent)")
    out.append(f"calendar_query not fired: {len(missed_cal)} of {tot['calendar_query']}")
    out.append("--- activations on NON-calendar_query intents (possible false positives) ---")
    for (nm, sanad), utts in fired.items():
        if nm != "calendar_query":
            for u in utts[:6]:
                out.append(f"  gold={nm} -> {sanad} | {u}")
    out.append("--- calendar_query sentences the rules missed (first 12) ---")
    for u in missed_cal[:12]:
        out.append(f"  {u}")

Path("data/derived/rules_check_massive.txt").write_text("\n".join(out), encoding="utf-8")
print("done")