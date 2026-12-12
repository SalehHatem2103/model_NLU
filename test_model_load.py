import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'

from transformers import AutoModel
import torch

print("Loading model on CPU...")
model = AutoModel.from_pretrained("UBC-NLP/MARBERTv2")
print("Model loaded!")
print(f"Params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

# Test forward pass
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("UBC-NLP/MARBERTv2")
inputs = tokenizer("hello world", return_tensors="pt")
with torch.no_grad():
    outputs = model(**inputs)
print(f"Output shape: {outputs.last_hidden_state.shape}")
print("SUCCESS")