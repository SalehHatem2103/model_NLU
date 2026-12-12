from transformers import AutoModel, AutoTokenizer
import os

os.environ['HF_HUB_OFFLINE'] = '1'

model_path = r'C:\Users\saleh\.cache\huggingface\hub\models--UBC-NLP--MARBERTv2\snapshots\fresh'

print("Loading model...")
model = AutoModel.from_pretrained(model_path, local_files_only=True)
print("Model loaded successfully!")

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
print("Tokenizer loaded successfully!")

# Test inference
inputs = tokenizer("مرحبا", return_tensors="pt")
outputs = model(**inputs)
print("Inference works! Output shape:", outputs.last_hidden_state.shape)