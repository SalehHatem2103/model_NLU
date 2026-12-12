import os
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
import json, sys
from pathlib import Path
import pandas as pd, torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification

K, M = "models/kandil7_marbert", "models/massive_marbert_e8"
dev = "cuda" if torch.cuda.is_available() else "cpu"
tokK, tokM = AutoTokenizer.from_pretrained(K), AutoTokenizer.from_pretrained(M)

def predict(model, tok, texts, max_len, bs=64):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(dev)
            out += model(**enc).logits.argmax(-1).cpu().tolist()
    return out

# بيانات القياس: validation / eval فقط (الـ test مقفول)
R = Path("raw/massive_ar/ar-SA")
dv = pd.read_parquet(R / "validation" / "0000.parquet")
mt, my = dv["utt"].astype(str).str.strip().tolist(), dv["intent"].astype(int).tolist()
KR = Path("raw/egyptian-voice-commands/egyptian_voice_commands")
dropE = set(json.loads(Path("data/derived/kandil7_dedup_index.json").read_text(encoding="utf-8"))["drop"]["eval"])
kt, ky, kd = [], [], []
for i, line in enumerate((KR / "eval.jsonl").read_text(encoding="utf-8").splitlines()):
    if not line.strip():
        continue
    x = json.loads(line)
    try:
        f = json.loads(x["messages"][-1]["content"])["function"]
    except Exception:
        continue
    kt.append(x["messages"][1]["content"].strip()); ky.append(f); kd.append(i not in dropE)

mk = AutoModelForSequenceClassification.from_pretrained(K)
mm = AutoModelForSequenceClassification.from_pretrained(M)
skd, smd = mk.state_dict(), mm.state_dict()
idK = mk.config.id2label

def build(base_path, lam):
    m = AutoModelForSequenceClassification.from_pretrained(base_path)
    sd = m.state_dict()
    for k in sd:
        if k.startswith("bert.") and sd[k].is_floating_point() and k in skd and k in smd:
            sd[k] = (1 - lam) * skd[k] + lam * smd[k]
    m.load_state_dict(sd)
    return m.to(dev)

out = [f"MASSIVE val n={len(my)} | Kandil7 eval n={len(ky)} (dedup subset n={sum(kd)}); lam = weight of MASSIVE encoder",
       "ACCEPT RULE (fixed beforehand): MASSIVE val acc >= 0.830 AND Kandil7 eval acc >= 0.96"]
for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
    pm = predict(build(M, lam), tokM, mt, 48)
    pk = [idK[i] for i in predict(build(K, lam), tokK, kt, 32)]
    ok = [a == b for a, b in zip(pk, ky)]
    ma, mf = accuracy_score(my, pm), f1_score(my, pm, average="macro")
    ka = sum(ok) / len(ok)
    kda = sum(o for o, d in zip(ok, kd) if d) / max(1, sum(kd))
    verdict = "ACCEPT" if ma >= 0.830 and ka >= 0.96 else "reject"
    out.append(f"lam={lam}: MASSIVE val acc={ma:.3f} F1={mf:.3f} | Kandil7 eval acc={ka:.3f} (dedup {kda:.3f}) -> {verdict}")
Path("data/derived/merge_eval.txt").write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
sys.stdout.flush()
os._exit(0)