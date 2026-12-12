import os
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.environ['HF_HUB_OFFLINE'] = '0'

from transformers import AutoModel
print("Loading model...")
m = AutoModel.from_pretrained('UBC-NLP/MARBERTv2')
print("Model loaded successfully!")
print(f"Parameters: {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M")