import torch
print("Step 1: Import done")
from transformers import AutoModel
print("Step 2: Transformers imported")
model = AutoModel.from_pretrained('UBC-NLP/MARBERTv2', local_files_only=False)
print("Step 3: Model loaded on CPU")
print("Model size:", sum(p.numel() for p in model.parameters()) / 1e6, "M params")
model = model.to('cuda')
print("Step 4: Model on CUDA")
print("Allocated:", torch.cuda.memory_allocated() / 1024**3, "GB")
print("Success!")