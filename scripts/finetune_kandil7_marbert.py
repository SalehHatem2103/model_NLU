import os
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

import argparse, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

MODEL = "UBC-NLP/MARBERT"
ROOT = Path("raw/egyptian-voice-commands/egyptian_voice_commands")
DROP = json.loads(Path("data/derived/kandil7_dedup_index.json").read_text(encoding="utf-8"))["drop"]
# Hyperparameters fixed in advance (not tuned on test)
MAX_LEN, BATCH, LR, EPOCHS = 32, 16, 3e-5, 10

def load(name, apply_drop):
    X, y = [], []
    drop = set(DROP[name]) if apply_drop else set()
    for i, line in enumerate((ROOT / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()):
        if not line.strip() or i in drop:
            continue
        r = json.loads(line)
        try:
            label = json.loads(r["messages"][-1]["content"])["function"]
        except Exception:
            continue                      # الصف المعطوب بيتخطى
        X.append(r["messages"][1]["content"].strip())
        y.append(label)
    return X, y

def run(seed, tok, label2id, data):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    dev = "cuda"
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=len(label2id)).to(dev)
    enc = lambda X: tok(X, padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")

    Xtr, ytr = data["train"]
    etr = enc(Xtr)
    ytr_t = torch.tensor([label2id[t] for t in ytr])
    n = len(Xtr)
    steps = EPOCHS * ((n + BATCH - 1) // BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    model.train()
    for ep in range(EPOCHS):
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            batch = {k: v[idx].to(dev) for k, v in etr.items()}
            loss = model(**batch, labels=ytr_t[idx].to(dev)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
            total += float(loss) * len(idx)
        print(f"  seed {seed} epoch {ep + 1}/{EPOCHS} train loss={total / n:.4f}", flush=True)

    model.eval()
    res = {}
    for name in ("test_original", "test_dedup", "eval_dedup"):
        X, y = data[name]
        e = enc(X)
        preds = []
        with torch.no_grad():
            for i in range(0, len(X), 32):
                b = {k: v[i:i + 32].to(dev) for k, v in e.items()}
                preds += model(**b).logits.argmax(-1).cpu().tolist()
        yt = [label2id[t] for t in y]
        res[name] = {"n": len(y),
                     "acc": float(accuracy_score(yt, preds)),
                     "macro_f1": float(f1_score(yt, preds, average="macro"))}
    del model, opt
    torch.cuda.empty_cache()
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    assert torch.cuda.is_available(), "CUDA not available"

    data = {
        "train": load("train", True),
        "test_original": load("test", False),
        "test_dedup": load("test", True),
        "eval_dedup": load("eval", True),
    }
    label2id = {l: i for i, l in enumerate(sorted(set(data["train"][1])))}
    tok = AutoTokenizer.from_pretrained(MODEL)

    all_res = []
    for seed in range(args.seeds):
        t0 = time.time()
        r = run(seed, tok, label2id, data)
        all_res.append(r)
        print(f"seed {seed} ({time.time() - t0:.0f}s):", json.dumps(r), flush=True)

    lines = [f"MARBERT fine-tune | lr={LR} epochs={EPOCHS} batch={BATCH} max_len={MAX_LEN} fp32 | seeds={args.seeds}",
             f"train(dedup)={len(data['train'][0])}"]
    for k in ("test_original", "test_dedup", "eval_dedup"):
        a = [r[k]["acc"] for r in all_res]
        f = [r[k]["macro_f1"] for r in all_res]
        lines.append(f"{k} (n={all_res[0][k]['n']}): acc={np.mean(a):.3f}±{np.std(a):.3f} macro-F1={np.mean(f):.3f}±{np.std(f):.3f}")
    Path("data/derived").mkdir(parents=True, exist_ok=True)
    Path("data/derived/marbert_kandil7_results.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    Path("data/derived/marbert_kandil7_results.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)

    sys.stdout.flush()
    os._exit(0)   # بيتجنب الـ crash اللي بيحصل وقت إغلاق Python