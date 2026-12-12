import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

print("1 tokenizer", flush=True)
tok = AutoTokenizer.from_pretrained("UBC-NLP/MARBERT")
print("2 model on cpu", flush=True)
m = AutoModelForSequenceClassification.from_pretrained("UBC-NLP/MARBERT", num_labels=10)
print("3 move to cuda", flush=True)
m = m.to("cuda")
print("   VRAM GB:", round(torch.cuda.memory_allocated() / 1e9, 2), flush=True)
x = tok(["اتصل بماما"] * 16, padding="max_length", max_length=32,
        truncation=True, return_tensors="pt").to("cuda")
print("4 forward", flush=True)
out = m(**x, labels=torch.zeros(16, dtype=torch.long, device="cuda"))
print("5 backward", flush=True)
out.loss.backward()
torch.cuda.synchronize()
print("OK peak VRAM GB:", round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)