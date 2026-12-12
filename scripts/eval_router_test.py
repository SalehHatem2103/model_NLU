import os
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
import json, sys
from collections import Counter
from pathlib import Path
import pandas as pd, pyarrow.parquet as pq

OUT = Path("data/derived/router_eval_TEST.txt")
if OUT.exists() or "--yes" not in sys.argv:
    print("One-shot test evaluation: run once with --yes (refuses if the result file already exists).")
    sys.exit(1)
from nlu_router import route

out = []
ROOT = Path("raw/massive_ar/ar-SA")
meta = pq.read_schema(ROOT / "train" / "0000.parquet").metadata or {}
NAMES = json.loads(meta[b"huggingface"].decode())["info"]["features"]["intent"]["names"]
EXPECT = {"calendar_query": "GET_APPOINTMENTS", "calendar_set": "CREATE_APPOINTMENT", "calendar_remove": "CANCEL_APPOINTMENT"}

df = pd.read_parquet(ROOT / "test" / "0000.parquet")
rows = [(u, NAMES[int(i)], route(u)) for u, i in zip(df["utt"].astype(str).str.strip(), df["intent"])]
out.append(f"== MASSIVE test (n={len(rows)}) ==")
for g, want in EXPECT.items():
    sub = [x for x in rows if x[1] == g]
    ok = sum(x[2]["intent"] == want for x in sub)
    out.append(f"{g} -> {want}: {ok}/{len(sub)} = {ok / len(sub):.1%}")
other = [x for x in rows if x[1] not in EXPECT]
trig = [x for x in other if x[2]["intent"] not in ("OUT_OF_SCOPE", "UNCLEAR")]
out.append(f"non-calendar gold (n={len(other)}): routed to a SANAD intent = {len(trig)} ({len(trig) / len(other):.1%}) {dict(Counter(x[2]['intent'] for x in trig).most_common())}")

K = Path("raw/egyptian-voice-commands/egyptian_voice_commands/test.jsonl")
DROP = set(json.loads(Path("data/derived/kandil7_dedup_index.json").read_text(encoding="utf-8"))["drop"]["test"])
EXP_K = {"call_contact": {"CALL_CONTACT"}, "send_whatsapp": {"SEND_MESSAGE"}, "send_voice_message": {"SEND_MESSAGE"},
         "emergency": {"SOS", "CONFIRM_SOS"}}
kr = []
for i, line in enumerate(K.read_text(encoding="utf-8").splitlines()):
    if not line.strip():
        continue
    x = json.loads(line)
    f = json.loads(x["messages"][-1]["content"])["function"]
    t = x["messages"][1]["content"].strip()
    r = route(t)
    kr.append((i, t, f, r["intent"], r["source"], r["intent"] in EXP_K.get(f, {"OUT_OF_SCOPE"})))
dd = [x for x in kr if x[0] not in DROP]
out.append(f"\n== Kandil7 test: original n={len(kr)} match={sum(x[5] for x in kr)} ({sum(x[5] for x in kr) / len(kr):.1%}) | dedup n={len(dd)} match={sum(x[5] for x in dd)} ({sum(x[5] for x in dd) / len(dd):.1%}) ==")
out += [f"  mismatch gold={x[2]} -> {x[3]} [{x[4]}] | {x[1]}" for x in kr if not x[5]]
out.append("NOTE: one-shot test run; no tuning after this. Kandil7 test not fully clean: its rows were seen during earlier inspection. Proxy mapping from gold labels to SANAD intents is approximate.")

OUT.write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
sys.stdout.flush()
os._exit(0)