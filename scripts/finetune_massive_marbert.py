import os
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

import argparse, json, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

MODEL = "UBC-NLP/MARBERT"
ROOT = Path("raw/massive_ar/ar-SA")
NUM_LABELS = 60
# Hyperparameters fixed in advance (not tuned on test)
MAX_LEN, BATCH, LR, EPOCHS = 48, 16, 3e-5, 3

def load(split):
    df = pd.read_parquet(ROOT / split / "0000.parquet")
    return df["utt"].astype(str).str.strip().tolist(), df["intent"].astype(int).tolist()

def evaluate(model, enc, y, dev):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(y), 64):
            b = {k: v[i:i + 64].to(dev) for k, v in enc.items()}
            preds += model(**b).logits.argmax(-1).cpu().tolist()
    return {"n": len(y), "acc": float(accuracy_score(y, preds)),
            "macro_f1": float(f1_score(y, preds, average="macro"))}

def run(seed, tok, data):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    dev = "cuda"
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=NUM_LABELS).to(dev)
    enc = lambda X: tok(X, padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")

    Xtr, ytr = data["train"]
    etr, eval_, etest = enc(Xtr), enc(data["validation"][0]), enc(data["test"][0])
    ytr_t = torch.tensor(ytr)
    n = len(Xtr)
    steps = EPOCHS * ((n + BATCH - 1) // BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            batch = {k: v[idx].to(dev) for k, v in etr.items()}
            loss = model(**batch, labels=ytr_t[idx].to(dev)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
            total += loss.item() * len(idx)
        val = evaluate(model, eval_, data["validation"][1], dev)
        print(f"  seed {seed} epoch {ep + 1}/{EPOCHS} train loss={total / n:.4f} | val acc={val['acc']:.3f}", flush=True)

    res = {"validation": val, "test": evaluate(model, etest, data["test"][1], dev)}
    del model, opt
    torch.cuda.empty_cache()
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=1)
    args = ap.parse_args()
    assert torch.cuda.is_available(), "CUDA not available"

    data = {s: load(s) for s in ("train", "validation", "test")}
    tr_texts = set(data["train"][0])
    overlap = sum(t in tr_texts for t in data["test"][0])
    info = (f"train={len(data['train'][0])} validation={len(data['validation'][0])} test={len(data['test'][0])} | "
            f"test texts also in train: {overlap}/{len(data['test'][0])}")
    print(info, flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    all_res = []
    for seed in range(args.seeds):
        t0 = time.time()
        r = run(seed, tok, data)
        all_res.append(r)
        print(f"seed {seed} ({time.time() - t0:.0f}s):", json.dumps(r), flush=True)

    lines = [f"MARBERT on MASSIVE ar-SA | lr={LR} epochs={EPOCHS} batch={BATCH} max_len={MAX_LEN} fp32 | seeds={args.seeds}", info]
    for k in ("validation", "test"):
        a = [r[k]["acc"] for r in all_res]
        f = [r[k]["macro_f1"] for r in all_res]
        lines.append(f"{k} (n={all_res[0][k]['n']}): acc={np.mean(a):.3f}±{np.std(a):.3f} macro-F1={np.mean(f):.3f}±{np.std(f):.3f}")
    Path("data/derived").mkdir(parents=True, exist_ok=True)
    Path("data/derived/marbert_massive_results.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    Path("data/derived/marbert_massive_results.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)
    sys.stdout.flush()
    os._exit(0)