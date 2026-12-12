#!/usr/bin/env python3
"""
MASSIVE Model Optimization Training Script

Supports controlled architecture experiments:
- Encoder freezing/unfreezing (top N layers)
- Classification head variants: linear, dropout+linear, MLP
- Pooling strategies: CLS, mean
- Layer-wise learning rate decay
- Different LR for encoder vs classification head
- Loss functions: CE, inv_freq, inv_sqrt, focal

Dataset is NEVER modified. All experiments use the existing leakage-free splits.
"""
import os
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

import argparse, json, csv, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq, torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification, AutoModel,
    get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="UBC-NLP/MARBERTv2")
ap.add_argument("--data-dir", type=str, default="experiments/dataset_audit/leakage_free_splits")
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--head-lr", type=float, default=None, help="LR for classification head (defaults to --lr)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tag", default="opt")
ap.add_argument("--batch", type=int, default=2)
ap.add_argument("--grad-accum", type=int, default=8)
ap.add_argument("--max-len", type=int, default=48)
ap.add_argument("--weight-decay", type=float, default=0.01)
ap.add_argument("--scheduler", type=str, default="linear", choices=["linear", "cosine"])
ap.add_argument("--warmup", type=float, default=0.1)
ap.add_argument("--class-weights", type=str, default=None, choices=[None, "inv_freq", "inv_sqrt", "cb"])
ap.add_argument("--focal-gamma", type=float, default=0.0)
# Architecture options
ap.add_argument("--freeze-layers", type=int, default=0, help="Number of bottom encoder layers to freeze (0-11)")
ap.add_argument("--unfreeze-top", type=int, default=12, help="Number of top encoder layers to train (0-12)")
ap.add_argument("--head-type", type=str, default="linear", choices=["linear", "dropout_linear", "mlp"])
ap.add_argument("--head-hidden", type=int, default=256, help="Hidden dim for MLP head")
ap.add_argument("--head-dropout", type=float, default=0.1, help="Dropout in classification head")
ap.add_argument("--pooling", type=str, default="cls", choices=["cls", "mean"])
ap.add_argument("--layerwise-lr-decay", type=float, default=1.0, help="LR multiplier per layer going down (1.0 = no decay)")
ap.add_argument("--exp-id", type=str, default="", help="Experiment ID for registry")
ap.add_argument("--val-only", action="store_true", help="Only run validation, no training")
args = ap.parse_args()

# ---- Directories ----
OPT_ROOT = Path("experiments/massive_optimization")
LOG_DIR = OPT_ROOT / "logs"
RESULT_DIR = OPT_ROOT / "results"
CKPT_DIR = OPT_ROOT / "checkpoints"
LOG_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

REGISTRY_PATH = OPT_ROOT / "experiment_registry.csv"

# ---- Logging ----
LOG_PATH = LOG_DIR / f"massive_{args.tag}_seed{args.seed}_log.txt"
def log(s):
    print(s, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(s + "\n")

# ---- Load data (READ-ONLY) ----
ROOT = Path(args.data_dir)
MAX_LEN = args.max_len
BATCH = args.batch
GRAD_ACCUM = args.grad_accum
EFFECTIVE_BATCH = BATCH * GRAD_ACCUM

ORIGINAL_ROOT = Path("raw/massive_ar/ar-SA")
meta = pq.read_schema(ORIGINAL_ROOT / "train" / "0000.parquet").metadata or {}
NAMES = json.loads(meta[b"huggingface"].decode())["info"]["features"]["intent"]["names"]
NUM_LABELS = len(NAMES)

def load(split):
    p1 = ROOT / split / "0000.parquet"
    p2 = ROOT / f"{split}.parquet"
    if p1.exists():
        df = pd.read_parquet(p1)
    elif p2.exists():
        df = pd.read_parquet(p2)
    else:
        raise FileNotFoundError(f"Could not find {split} data at {p1} or {p2}")
    return df["utt"].astype(str).str.strip().tolist(), df["intent"].astype(int).tolist()

data = {s: load(s) for s in ("train", "validation", "test")}
ytr = data["train"][1]
yva = data["validation"][1]
yte = data["test"][1]

# ---- Tokenizer ----
tok = AutoTokenizer.from_pretrained(args.model)
enc = lambda X: tok(X, padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")
etr = enc(data["train"][0])
eva = enc(data["validation"][0])
ete = enc(data["test"][0])

ytr_t = torch.tensor(ytr)
yva_t = torch.tensor(yva)
yte_t = torch.tensor(yte)

dev = "cuda" if torch.cuda.is_available() else "cpu"
n_train = len(ytr)

# ---- Class weights (from training split only) ----
class_weights_tensor = None
class_weight_info = "none"
if args.class_weights:
    train_counts = np.bincount(ytr, minlength=NUM_LABELS).astype(float)
    if args.class_weights == "inv_freq":
        weights = 1.0 / np.maximum(train_counts, 1)
    elif args.class_weights == "inv_sqrt":
        weights = 1.0 / np.sqrt(np.maximum(train_counts, 1))
    elif args.class_weights == "cb":
        beta = 0.9999
        effective_num = (1 - beta ** train_counts) / (1 - beta)
        weights = 1.0 / effective_num
    weights = weights / weights.sum() * NUM_LABELS
    class_weights_tensor = torch.tensor(weights, dtype=torch.float32).to(dev)
    class_weight_info = f"{args.class_weights} (min={weights.min():.4f}, max={weights.max():.4f})"

# ---- Focal loss ----
def focal_loss(logits, labels, gamma=2.0, weight=None):
    ce = torch.nn.functional.cross_entropy(logits, labels, weight=weight, reduction="none")
    pt = torch.exp(-ce)
    fl = ((1 - pt) ** gamma) * ce
    return fl.mean()

# ---- Custom model with architecture options ----
class OptimizedMASSIVE(nn.Module):
    def __init__(self, model_name, num_labels, freeze_layers=0, unfreeze_top=12,
                 head_type="linear", head_hidden=256, head_dropout=0.1,
                 pooling="cls", layerwise_lr_decay=1.0):
        super().__init__()
        self.pooling = pooling
        self.head_type = head_type
        self.layerwise_lr_decay = layerwise_lr_decay

        # Load base encoder (MARBERTv2)
        self.encoder = AutoModel.from_pretrained(model_name)
        self.hidden_size = self.encoder.config.hidden_size
        self.num_layers = self.encoder.config.num_hidden_layers

        # Freeze bottom layers
        if freeze_layers > 0:
            # Embeddings
            for param in self.encoder.embeddings.parameters():
                param.requires_grad = False
            # Bottom encoder layers
            for i in range(freeze_layers):
                if i < len(self.encoder.encoder.layer):
                    for param in self.encoder.encoder.layer[i].parameters():
                        param.requires_grad = False

        # Unfreeze only top N layers (rest frozen)
        if unfreeze_top < self.num_layers:
            start_layer = self.num_layers - unfreeze_top
            for i in range(self.num_layers):
                if i < start_layer:
                    for param in self.encoder.encoder.layer[i].parameters():
                        param.requires_grad = False

        # Classification head
        if head_type == "linear":
            self.classifier = nn.Linear(self.hidden_size, num_labels)
        elif head_type == "dropout_linear":
            self.classifier = nn.Sequential(
                nn.Dropout(head_dropout),
                nn.Linear(self.hidden_size, num_labels)
            )
        elif head_type == "mlp":
            self.classifier = nn.Sequential(
                nn.Dropout(head_dropout),
                nn.Linear(self.hidden_size, head_hidden),
                nn.GELU(),
                nn.Dropout(head_dropout),
                nn.Linear(head_hidden, num_labels)
            )

    def get_pooled_output(self, outputs):
        if self.pooling == "cls":
            return outputs.last_hidden_state[:, 0, :]  # [CLS] token
        elif self.pooling == "mean":
            # Mean pooling with attention mask
            last_hidden = outputs.last_hidden_state
            mask = outputs.attention_mask if hasattr(outputs, 'attention_mask') else None
            if mask is not None:
                mask = mask.unsqueeze(-1).float()
                sum_embeddings = torch.sum(last_hidden * mask, dim=1)
                sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
                return sum_embeddings / sum_mask
            else:
                return torch.mean(last_hidden, dim=1)

    def forward(self, input_ids, attention_mask, token_type_ids=None, labels=None):
        encoder_outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        pooled = self.get_pooled_output(encoder_outputs)
        logits = self.classifier(pooled)

        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(logits, labels)

        return type("Output", (), {"loss": loss, "logits": logits})()

    def get_layer_groups(self):
        """Return parameter groups for layer-wise LR decay."""
        groups = []
        # Embeddings (layer 0 equivalent)
        emb_params = [p for p in self.encoder.embeddings.parameters() if p.requires_grad]
        if emb_params:
            groups.append({"params": emb_params, "lr_multiplier": self.layerwise_lr_decay ** self.num_layers})
        # Encoder layers (bottom to top)
        for i in range(self.num_layers):
            layer_params = [p for p in self.encoder.encoder.layer[i].parameters() if p.requires_grad]
            if layer_params:
                # Layer i gets decay^(num_layers - i), so top layers have higher LR
                groups.append({"params": layer_params, "lr_multiplier": self.layerwise_lr_decay ** (self.num_layers - i)})
        # Pooling has no params (CLS or mean)
        # Classification head
        head_params = [p for p in self.classifier.parameters() if p.requires_grad]
        if head_params:
            groups.append({"params": head_params, "lr_multiplier": 1.0})
        return groups


def get_logits(model, enc_dict, n, dev):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, n, 64):
            b = {k: v[i:i + 64].to(dev) for k, v in enc_dict.items()}
            res = model(**b)
            out.append(res.logits.float().cpu().numpy())
    return np.concatenate(out)


def evaluate(model, enc_dict, y_true, dev, tag="val"):
    """Full evaluation with all required metrics."""
    model.eval()
    logits = get_logits(model, enc_dict, len(y_true), dev)
    preds = logits.argmax(1)
    acc = accuracy_score(y_true, preds)
    macro_f1 = f1_score(y_true, preds, average="macro")
    macro_p, macro_r, _, _ = precision_recall_fscore_support(y_true, preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, preds, average="weighted", zero_division=0)
    per_class = precision_recall_fscore_support(y_true, preds, average=None, zero_division=0)
    # Calendar F1 (corrected)
    cal_indices = [32, 50, 30]  # calendar_query, calendar_set, calendar_remove
    cal_f1s = f1_score(y_true, preds, labels=cal_indices, average=None, zero_division=0)
    # Confusion matrix
    cm = confusion_matrix(y_true, preds, labels=list(range(NUM_LABELS)))
    return {
        "tag": tag,
        "acc": acc,
        "macro_f1": macro_f1,
        "macro_p": macro_p,
        "macro_r": macro_r,
        "weighted_f1": weighted_f1,
        "per_class_p": per_class[0],
        "per_class_r": per_class[1],
        "per_class_f1": per_class[2],
        "cal_f1_query": cal_f1s[0],
        "cal_f1_set": cal_f1s[1],
        "cal_f1_remove": cal_f1s[2],
        "logits": logits,
        "preds": preds,
        "confusion_matrix": cm,
    }


# ---- Build model ----
log(f"config: model={args.model} epochs={args.epochs} lr={args.lr} head_lr={args.head_lr} batch={BATCH} grad_accum={GRAD_ACCUM} eff_batch={EFFECTIVE_BATCH} max_len={MAX_LEN} seed={args.seed} wd={args.weight_decay} sched={args.scheduler} warmup={args.warmup} class_weights={args.class_weights} focal_gamma={args.focal_gamma} data_dir={ROOT}")
log(f"device: {dev}")
if dev == "cuda":
    log(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB)")
log(f"architecture: freeze_layers={args.freeze_layers} unfreeze_top={args.unfreeze_top} head_type={args.head_type} head_hidden={args.head_hidden} head_dropout={args.head_dropout} pooling={args.pooling} layerwise_lr_decay={args.layerwise_lr_decay}")
log(f"class_weights: {class_weight_info}")

model = OptimizedMASSIVE(
    args.model, NUM_LABELS,
    freeze_layers=args.freeze_layers,
    unfreeze_top=args.unfreeze_top,
    head_type=args.head_type,
    head_hidden=args.head_hidden,
    head_dropout=args.head_dropout,
    pooling=args.pooling,
    layerwise_lr_decay=args.layerwise_lr_decay,
).to(dev)

# Count trainable params
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
log(f"total_params={total_params:,} trainable_params={trainable_params:,} ({100*trainable_params/total_params:.1f}%)")

# ---- Optimizer with layer-wise LR decay ----
head_lr = args.head_lr if args.head_lr is not None else args.lr

if args.layerwise_lr_decay < 1.0 and args.freeze_layers < args.num_layers:
    # Use layer groups
    param_groups = []
    for group in model.get_layer_groups():
        lr_multiplier = group.pop("lr_multiplier")
        # Assign LR: encoder layers get lr * multiplier, head gets head_lr
        base_lr = head_lr if lr_multiplier == 1.0 and len(group["params"]) > 0 and any(
            p.shape == (NUM_LABELS, model.hidden_size) or p.shape == (model.hidden_size,) for p in group["params"][:1]
        ) else args.lr
        # Simpler approach: head gets head_lr, encoder gets lr * multiplier
        is_head = any(p.shape == (NUM_LABELS, model.hidden_size) for p in group["params"][:1]) or \
                  any(p.shape == (model.hidden_size, args.head_hidden) for p in group["params"][:1]) if args.head_type == "mlp" else False
        if is_head or lr_multiplier == 1.0:
            # Check if this is the head group (last group)
            param_groups.append({"params": group["params"], "lr": head_lr, "weight_decay": args.weight_decay})
        else:
            param_groups.append({"params": group["params"], "lr": args.lr * lr_multiplier, "weight_decay": args.weight_decay})
else:
    # Simple two-group: encoder and head
    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = [p for p in model.classifier.parameters() if p.requires_grad]
    param_groups = []
    if encoder_params:
        param_groups.append({"params": encoder_params, "lr": args.lr, "weight_decay": args.weight_decay})
    if head_params:
        param_groups.append({"params": head_params, "lr": head_lr, "weight_decay": args.weight_decay})

opt = torch.optim.AdamW(param_groups)

# Log LR per group
for i, pg in enumerate(opt.param_groups):
    log(f"  opt group {i}: lr={pg['lr']:.2e} params={sum(p.numel() for p in pg['params']):,}")

if args.scheduler == "linear":
    steps_per_epoch = (n_train + BATCH - 1) // BATCH
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(args.warmup * total_steps)
    sch = get_linear_schedule_with_warmup(opt, warmup_steps, total_steps)
else:
    steps_per_epoch = (n_train + BATCH - 1) // BATCH
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(args.warmup * total_steps)
    sch = get_cosine_schedule_with_warmup(opt, warmup_steps, total_steps)

log(f"  steps_per_epoch={steps_per_epoch} total_steps={total_steps} warmup={warmup_steps}")

# ---- Validation-only mode ----
if args.val_only:
    res = evaluate(model, eva, yva, dev, tag="val")
    log(f"  VAL acc={res['acc']:.4f} macro-F1={res['macro_f1']:.4f} macro-P={res['macro_p']:.4f} macro-R={res['macro_r']:.4f} weighted-F1={res['weighted_f1']:.4f}")
    log(f"  calendar_query F1={res['cal_f1_query']:.4f} calendar_set F1={res['cal_f1_set']:.4f} calendar_remove F1={res['cal_f1_remove']:.4f}")
    # Save val logits
    np.save(RESULT_DIR / f"massive_{args.tag}_seed{args.seed}_val_logits.npy", res["logits"])
    np.save(RESULT_DIR / f"massive_{args.tag}_seed{args.seed}_val_preds.npy", res["preds"])
    log(f"  Validation-only complete.")
    sys.exit(0)

# ---- Training loop ----
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
if dev == "cuda":
    torch.cuda.manual_seed_all(args.seed)

best_val_f1 = 0.0
best_epoch = 0
history = []

for ep in range(args.epochs):
    model.train()
    perm = torch.randperm(n_train)
    total_loss = 0.0
    opt.zero_grad()
    ep_start = time.time()

    for i in range(0, n_train, BATCH):
        idx = perm[i:i + BATCH]
        batch = {k: v[idx].to(dev) for k, v in etr.items()}
        labels = ytr_t[idx].to(dev)
        batch["labels"] = labels

        res = model(**batch)
        logits = res.logits

        if args.focal_gamma > 0:
            loss = focal_loss(logits, labels, gamma=args.focal_gamma, weight=class_weights_tensor)
        else:
            if class_weights_tensor is not None:
                loss = torch.nn.functional.cross_entropy(logits, labels, weight=class_weights_tensor)
            else:
                loss = res.loss

        loss = loss / GRAD_ACCUM
        loss.backward()
        total_loss += loss.item() * len(idx) * GRAD_ACCUM

        if (i // BATCH + 1) % GRAD_ACCUM == 0 or (i + BATCH) >= n_train:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            opt.zero_grad()

    # Validation
    vres = evaluate(model, eva, yva, dev, tag="val")
    ep_time = time.time() - ep_start
    log(f"  seed {args.seed} epoch {ep + 1}/{args.epochs} loss={total_loss / n_train:.4f} | val acc={vres['acc']:.4f} macro-F1={vres['macro_f1']:.4f} | time={ep_time:.1f}s")
    log(f"    calendar_query F1={vres['cal_f1_query']:.4f} calendar_set F1={vres['cal_f1_set']:.4f} calendar_remove F1={vres['cal_f1_remove']:.4f}")

    history.append({
        "epoch": ep + 1,
        "loss": total_loss / n_train,
        "val_acc": vres["acc"],
        "val_macro_f1": vres["macro_f1"],
        "cal_f1_query": vres["cal_f1_query"],
        "cal_f1_set": vres["cal_f1_set"],
        "cal_f1_remove": vres["cal_f1_remove"],
    })

    if vres["macro_f1"] > best_val_f1:
        best_val_f1 = vres["macro_f1"]
        best_epoch = ep + 1

# ---- Save best model state ----
model_state = model.state_dict()

# ---- Test evaluation ----
tres = evaluate(model, ete, yte, dev, tag="test")
log(f"  seed {args.seed} TEST acc={tres['acc']:.4f} macro-F1={tres['macro_f1']:.4f} macro-P={tres['macro_p']:.4f} macro-R={tres['macro_r']:.4f} weighted-F1={tres['weighted_f1']:.4f}")
log(f"    calendar_query F1={tres['cal_f1_query']:.4f} calendar_set F1={tres['cal_f1_set']:.4f} calendar_remove F1={tres['cal_f1_remove']:.4f}")

# Save logits and predictions
np.save(RESULT_DIR / f"massive_{args.tag}_seed{args.seed}_val_logits.npy", vres["logits"])
np.save(RESULT_DIR / f"massive_{args.tag}_seed{args.seed}_val_preds.npy", vres["preds"])
np.save(RESULT_DIR / f"massive_{args.tag}_seed{args.seed}_test_logits.npy", tres["logits"])
np.save(RESULT_DIR / f"massive_{args.tag}_seed{args.seed}_test_preds.npy", tres["preds"])
np.save(RESULT_DIR / f"massive_{args.tag}_seed{args.seed}_test_cm.npy", tres["confusion_matrix"])

# Per-class report
per_class_lines = []
for i, name in enumerate(NAMES):
    per_class_lines.append(f"    {name}: P={tres['per_class_p'][i]:.4f} R={tres['per_class_r'][i]:.4f} F1={tres['per_class_f1'][i]:.4f}")
log(f"  Per-class test metrics:")
for line in per_class_lines:
    log(line)

# ---- Save model checkpoint ----
ckpt_path = CKPT_DIR / f"massive_{args.tag}_seed{args.seed}"
ckpt_path.mkdir(parents=True, exist_ok=True)
torch.save({
    "model_state_dict": model_state,
    "config": {
        "model": args.model,
        "num_labels": NUM_LABELS,
        "head_type": args.head_type,
        "head_hidden": args.head_hidden,
        "head_dropout": args.head_dropout,
        "pooling": args.pooling,
        "freeze_layers": args.freeze_layers,
        "unfreeze_top": args.unfreeze_top,
        "layerwise_lr_decay": args.layerwise_lr_decay,
    },
    "id2label": {i: NAMES[i] for i in range(NUM_LABELS)},
    "label2id": {NAMES[i]: i for i in range(NUM_LABELS)},
    "epoch": best_epoch,
    "best_val_f1": best_val_f1,
    "test_acc": tres["acc"],
    "test_macro_f1": tres["macro_f1"],
}, ckpt_path / "checkpoint.pt")
tok.save_pretrained(ckpt_path)
log(f"  Checkpoint saved to {ckpt_path}")

# ---- Update experiment registry ----
registry_row = {
    "exp_id": args.exp_id or f"{args.tag}_seed{args.seed}",
    "tag": args.tag,
    "seed": args.seed,
    "model": args.model,
    "epochs": args.epochs,
    "lr": args.lr,
    "head_lr": head_lr,
    "batch": BATCH,
    "grad_accum": GRAD_ACCUM,
    "max_len": MAX_LEN,
    "weight_decay": args.weight_decay,
    "scheduler": args.scheduler,
    "warmup": args.warmup,
    "class_weights": args.class_weights or "none",
    "focal_gamma": args.focal_gamma,
    "freeze_layers": args.freeze_layers,
    "unfreeze_top": args.unfreeze_top,
    "head_type": args.head_type,
    "head_hidden": args.head_hidden,
    "head_dropout": args.head_dropout,
    "pooling": args.pooling,
    "layerwise_lr_decay": args.layerwise_lr_decay,
    "trainable_params": trainable_params,
    "best_val_acc": max(h["val_acc"] for h in history),
    "best_val_macro_f1": best_val_f1,
    "best_epoch": best_epoch,
    "test_acc": tres["acc"],
    "test_macro_f1": tres["macro_f1"],
    "test_macro_p": tres["macro_p"],
    "test_macro_r": tres["macro_r"],
    "test_weighted_f1": tres["weighted_f1"],
    "cal_f1_query": tres["cal_f1_query"],
    "cal_f1_set": tres["cal_f1_set"],
    "cal_f1_remove": tres["cal_f1_remove"],
    "checkpoint_path": str(ckpt_path),
    "status": "completed",
}

# Write/update registry
write_header = not REGISTRY_PATH.exists()
with open(REGISTRY_PATH, "a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(registry_row.keys()))
    if write_header:
        writer.writeheader()
    writer.writerow(registry_row)

log(f"  Registry updated: {REGISTRY_PATH}")
log(f"  seed {args.seed} done | best val macro-F1={best_val_f1:.4f} (epoch {best_epoch}) | test acc={tres['acc']:.4f} test macro-F1={tres['macro_f1']:.4f}")
log("DONE")
sys.stdout.flush()
os._exit(0)