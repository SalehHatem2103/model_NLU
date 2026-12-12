import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'

import logging
logging.basicConfig(filename='model_load.log', level=logging.DEBUG)
logger = logging.getLogger(__name__)

logger.info("Starting model load test")
print("Starting model load test")

from transformers import AutoModel
logger.info("AutoModel imported")
print("AutoModel imported")

logger.info("Loading model...")
m = AutoModel.from_pretrained('UBC-NLP/MARBERTv2', local_files_only=True)
logger.info("Model loaded!")
print("Model loaded!")

logger.info(f"Params: {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M")
print(f"Params: {sum(p.numel() for p in m.parameters()) / 1e6:.1f}M")

logger.info("SUCCESS")
print("SUCCESS")