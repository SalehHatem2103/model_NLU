import sys
import torch
import transformers
import safetensors

print("Python:", sys.version, flush=True)
print("PyTorch:", torch.__version__, flush=True)
print("Transformers:", transformers.__version__, flush=True)
print("Safetensors:", safetensors.__version__, flush=True)

print("CUDA available:", torch.cuda.is_available(), flush=True)

print("Environment check completed!", flush=True)