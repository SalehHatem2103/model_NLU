import os
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
import json, sys
from collections import Counter
from pathlib import Path
import pandas as pd, pyarrow.parquet as pq
from nlu_router import route

out = []
ROOT = Path("raw/massive_ar/ar-SA")
meta = pq.read_schema(ROOT / "train" / "0000.parquet").metadata or {}
NAMES = json.loads(meta[b"huggingface"].decode())["info"]["features"]["intent"]["names"]
EXPECT = {"calendar_query": "GET_APPOINTMENTS", "calendar_set": "CREATE_APPOINTMENT", "calendar_remove": "CANCEL_APPOINTMENT"}

df = pd.read_parquet(ROOT / "validation" / "0000.parquet")
rows = []
for utt, i in zip(df["utt"].astype(str).str.strip(), df["intent"].astype(int)):
    r = route(utt)
    rows.append((utt, NAMES[i], r["intent"], r["source"]))

out.append(f"== MASSIVE validation (n={len(rows)}) ==")
for g, want in EXPECT.items():
    sub = [x for x in rows if x[1] == g]
    ok = sum(x[2] == want for x in sub)
    out.append(f"{g} -> expected {want}: {ok}/{len(sub)} = {ok/len(sub):.1%}   routed as: {dict(Counter(x[2] for x in sub).most_common(5))}")
other = [x for x in rows if x[1] not in EXPECT]
trig = [x for x in other if x[2] not in ("OUT_OF_SCOPE", "UNCLEAR")]
out.append(f"non-calendar gold (n={len(other)}): routed to a SANAD intent = {len(trig)} ({len(trig)/len(other):.1%})  {dict(Counter(x[2] for x in trig).most_common())}")
out.append("--- by source (non-calendar triggers) --- " + str(dict(Counter(x[3] for x in trig))))
out.append("--- 15 non-calendar sentences routed to a SANAD intent ---")
out += [f"  [{x[2]}/{x[3]}] gold={x[1]} | {x[0]}" for x in trig[:15]]

K = Path("raw/egyptian-voice-commands/egyptian_voice_commands/eval.jsonl")
EXP_K = {"call_contact": {"CALL_CONTACT"}, "send_whatsapp": {"SEND_MESSAGE"}, "send_voice_message": {"SEND_MESSAGE"},
         "emergency": {"SOS", "CONFIRM_SOS"}}
kr = []
for line in K.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    x = json.loads(line)
    try:
        f = json.loads(x["messages"][-1]["content"])["function"]
    except Exception:
        continue
    t = x["messages"][1]["content"].strip()
    r = route(t)
    kr.append((t, f, r["intent"], r["source"], r["intent"] in EXP_K.get(f, {"OUT_OF_SCOPE"})))
out.append(f"\n== Kandil7 eval (n={len(kr)}; 30 of 50 original rows also appear in train, so optimistic) ==")
out.append(f"router matches expected SANAD intent: {sum(x[4] for x in kr)}/{len(kr)}")
out.append("--- mismatches ---")
out += [f"  gold={x[1]} -> {x[2]} [{x[3]}] | {x[0]}" for x in kr if not x[4]]
out.append("NOTE: proxy evaluation; the mapping from gold labels to SANAD intents is approximate (e.g. calendar_* is general, not doctor appointments).")

Path("data/derived").mkdir(parents=True, exist_ok=True)
Path("data/derived/router_eval_val.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
sys.stdout.flush()
os._exit(0)