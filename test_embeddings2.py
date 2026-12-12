#!/usr/bin/env python3
import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'

import pandas as pd
import pyarrow.parquet as pq
import json
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoConfig, AutoModel
import torch
import sys

ROOT = Path("raw/massive_ar/ar-SA")

def log(msg):
    print(msg, flush=True)
    sys.stdout.flush()

log("Loading label names...")
meta = pq.read_schema(ROOT / "train" / "0000.parquet").metadata or {}
NAMES = json.loads(meta[b"huggingface"].decode())["info"]["features"]["intent"]["names"]
log(f"Loaded {len(NAMES)} labels")

data = {}
for split in ["train", "validation", "test"]:
    df = pd.read_parquet(ROOT / split / "0000.parquet")
    df["split"] = split
    df["row_id"] = range(len(df))
    data[split] = df

all_data = pd.concat([data["train"], data["validation"], data["test"]], ignore_index=True)
log(f"Total samples: {len(all_data)}")

device = "cpu"
log(f"Loading MARBERTv2 on {device}...")
model_path = r"C:\Users\saleh\.cache\huggingface\hub\models--UBC-NLP--MARBERTv2\snapshots\fresh"

tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
log("Tokenizer loaded")

config = AutoConfig.from_pretrained(model_path, local_files_only=True)
model = AutoModel.from_config(config)
log("Model from config created")

# Load state dict and strip bert. prefix
import torch
state_path = model_path + r"\pytorch_model.bin"
state = torch.load(state_path, map_location='cpu')
log("State dict loaded")

new_state = {k.replace('bert.', ''): v for k, v in state.items()}
missing, unexpected = model.load_state_dict(new_state, strict=False)
log(f"State dict loaded into model. Missing: {len(missing)}, Unexpected: {len(unexpected)}")

model = model.to(device)
model.eval()
log("Model ready")

log("Computing embeddings (first 100 samples)...")
embeddings = []
batch_size = 64
with torch.no_grad():
    for i in range(0, min(100, len(all_data)), batch_size):
        batch_texts = all_data["utt"].iloc[i:i+batch_size].tolist()
        inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        outputs = model(**inputs)
        cls_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        embeddings.append(cls_emb)
        log(f"  Processed {i}/{min(100, len(all_data))}")

embeddings = np.vstack(embeddings).astype('float32')
log(f"Embeddings shape: {embeddings.shape}")
log("SUCCESS!")