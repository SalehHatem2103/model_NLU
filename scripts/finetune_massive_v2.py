import os
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

import argparse, json, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq, torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--tag", default="e8")
args = ap.parse_args()

MODEL, ROOT = "UBC-NLP/MARBERT", Path("raw/massive_ar/ar-SA")
MAX_LEN, BATCH = 48, 16
Path("data/derived").mkdir(parents=True, exist_ok=True)
LOG = Path(f"data/derived/massive_{args.tag}_log.txt")

def log(s):
    print(s, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(s + "\n")

meta = pq.read_schema(ROOT / "train" / "0000.parquet").metadata or {}
NAMES = json.loads(meta[b"huggingface"].decode())["info"]["features"]["intent"]["names"]

def load(split):
    df = pd.read_parquet(ROOT / split / "0000.parquet")
    return df["id"].tolist(), df["utt"].astype(str).str.strip().tolist(), df["intent"].astype(int).tolist()

def predict(model, enc, n, dev):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, n, 64):
            b = {k: v[i:i + 64].to(dev) for k, v in enc.items()}
            out += model(**b).logits.argmax(-1).cpu().tolist()
    return out

def met(y, p):
    return {"n": len(y), "acc": float(accuracy_score(y, p)), "macro_f1": float(f1_score(y, p, average="macro"))}

data = {s: load(s) for s in ("train", "validation", "test")}
tok = AutoTokenizer.from_pretrained(MODEL)
enc = lambda X: tok(X, padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")
etr, eva, ete = enc(data["train"][1]), enc(data["validation"][1]), enc(data["test"][1])
ytr = torch.tensor(data["train"][2])
dev, n = "cuda", len(ytr)
log(f"config: epochs={args.epochs} lr={args.lr} batch={BATCH} max_len={MAX_LEN} seeds={args.seeds}")

results = []
for seed in range(args.seeds):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    t0 = time.time()
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=len(NAMES), id2label=dict(enumerate(NAMES)),
        label2id={m: i for i, m in enumerate(NAMES)}).to(dev)
    steps = args.epochs * ((n + BATCH - 1) // BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    for ep in range(args.epochs):
        model.train()
        perm, total = torch.randperm(n), 0.0
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            batch = {k: v[idx].to(dev) for k, v in etr.items()}
            loss = model(**batch, labels=ytr[idx].to(dev)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
            total += loss.item() * len(idx)
        pv = predict(model, eva, len(data["validation"][2]), dev)       # val فقط أثناء التدريب
        m = met(data["validation"][2], pv)
        log(f"  seed {seed} epoch {ep + 1}/{args.epochs} loss={total / n:.4f} | val acc={m['acc']:.3f} F1={m['macro_f1']:.3f}")
    pt = predict(model, ete, len(data["test"][2]), dev)                  # test مرة واحدة في الآخر
    r = {"validation": met(data["validation"][2], pv), "test": met(data["test"][2], pt)}
    results.append(r)
    log(f"seed {seed} ({time.time() - t0:.0f}s): {json.dumps(r)}")
    Path(f"data/derived/massive_{args.tag}_preds_seed{seed}.json").write_text(json.dumps({
        "validation": {"id": data["validation"][0], "pred": pv},
        "test": {"id": data["test"][0], "pred": pt}}), encoding="utf-8")
    if seed == 0:
        out = Path(f"models/massive_marbert_{args.tag}")
        out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out); tok.save_pretrained(out)
    del model, opt
    torch.cuda.empty_cache()

lines = [f"MARBERT on MASSIVE ar-SA [{args.tag}] epochs={args.epochs} lr={args.lr} seeds={len(results)}"]
for k in ("validation", "test"):
    a = [r[k]["acc"] for r in results]; f = [r[k]["macro_f1"] for r in results]
    lines.append(f"{k}: acc={np.mean(a):.3f}±{np.std(a):.3f} macro-F1={np.mean(f):.3f}±{np.std(f):.3f}")
Path(f"data/derived/massive_{args.tag}_results.txt").write_text("\n".join(lines), encoding="utf-8")
log("\n".join(lines))
sys.stdout.flush()
os._exit(0)