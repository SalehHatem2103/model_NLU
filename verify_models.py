from pathlib import Path
import json
import torch
from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification
from safetensors.torch import load_file

# Test Kandil7 model
print('=== KANDIL7 MODEL ===')
kandil_path = Path('models/kandil7_marbert')
config = AutoConfig.from_pretrained(kandil_path)
print(f'Config: {config.model_type}, num_labels={config.num_labels}')
print(f'id2label: {config.id2label}')

tokenizer = AutoTokenizer.from_pretrained(kandil_path)
print(f'Tokenizer: vocab_size={tokenizer.vocab_size}')

# Load model manually (like in training)
model = AutoModelForSequenceClassification.from_config(config)
state_dict = load_file(kandil_path / 'model.safetensors')
model.load_state_dict(state_dict)
model.eval()
print(f'Model loaded successfully, params: {sum(p.numel() for p in model.parameters()):,}')

# Test inference
text = 'اتصل بأحمد'
enc = tokenizer([text], truncation=True, max_length=32, return_tensors='pt')
with torch.no_grad():
    logits = model(**enc).logits
    pred = logits.argmax(-1).item()
    prob = logits.softmax(-1)[0, pred].item()
print(f'Test: "{text}" -> {config.id2label[pred]} (conf={prob:.3f})')

print()

# Test MASSIVE model (e8)
print('=== MASSIVE MODEL (e8) ===')
massive_path = Path('models/massive_marbert_e8')
config = AutoConfig.from_pretrained(massive_path)
print(f'Config: {config.model_type}, num_labels={config.num_labels}')

tokenizer = AutoTokenizer.from_pretrained(massive_path)
print(f'Tokenizer: vocab_size={tokenizer.vocab_size}')

model = AutoModelForSequenceClassification.from_config(config)
state_dict = load_file(massive_path / 'model.safetensors')
model.load_state_dict(state_dict)
model.eval()
print(f'Model loaded successfully, params: {sum(p.numel() for p in model.parameters()):,}')

# Test inference
text = 'عندك موعد بكره؟'
enc = tokenizer([text], truncation=True, max_length=48, return_tensors='pt')
with torch.no_grad():
    logits = model(**enc).logits
    pred = logits.argmax(-1).item()
    prob = logits.softmax(-1)[0, pred].item()
print(f'Test: "{text}" -> {config.id2label[pred]} (conf={prob:.3f})')