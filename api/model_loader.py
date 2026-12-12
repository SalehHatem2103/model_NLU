"""
SANAD NLU API - Model Loader
Loads and manages ARBERTv2 and Kandil7 models.
"""
import os
import logging
from pathlib import Path
from typing import Dict, Tuple, Any, Optional

# Apply torchvision patch BEFORE importing transformers
import api.torchvision_patch  # noqa: F401

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from api.config import get_settings

logger = logging.getLogger(__name__)

# Global model cache - use Any for model type to avoid importing PreTrainedModel
# which triggers torchvision import chain causing issues on Python 3.15
_models_cache: Dict[str, Tuple[Any, Any]] = {}
_models_loaded: bool = False


def _normalize_path(path: str) -> Path:
    """Resolve model path relative to project root."""
    p = Path(path)
    if not p.is_absolute():
        project_root = Path(__file__).parent.parent
        p = project_root / path
    return p.resolve()


def verify_model_checkpoint(model_path: Path, model_name: str) -> bool:
    """Verify that all required files exist for a model checkpoint."""
    required_files = [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    ]

    missing = []
    for f in required_files:
        if not (model_path / f).exists():
            missing.append(f)

    if missing:
        logger.error(f"{model_name} checkpoint missing files: {missing} at {model_path}")
        return False

    logger.info(f"{model_name} checkpoint verified at {model_path}")
    return True


def load_model(model_path: str, device: str = "cpu") -> Tuple[Any, PreTrainedModel]:
    """
    Load a single model and tokenizer.

    Args:
        model_path: Path to model directory
        device: Device to load model on ("cpu" or "cuda")

    Returns:
        Tuple of (tokenizer, model)
    """
    path = _normalize_path(model_path)

    if not verify_model_checkpoint(path, path.name):
        raise RuntimeError(f"Model checkpoint verification failed: {path}")

    logger.info(f"Loading model from {path} on {device}...")

    try:
        tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            str(path),
            local_files_only=True,
            torch_dtype=torch.float32,
        )
        model.to(device)
        model.eval()

        # Warm up with a dummy inference
        with torch.no_grad():
            dummy = tokenizer("test", return_tensors="pt", truncation=True, max_length=32)
            dummy = {k: v.to(device) for k, v in dummy.items()}
            _ = model(**dummy).logits

        logger.info(f"Model {path.name} loaded successfully on {device}")
        return tokenizer, model

    except Exception as e:
        logger.error(f"Failed to load model from {path}: {e}")
        raise


def load_all_models() -> Dict[str, Tuple[Any, PreTrainedModel]]:
    """
    Load all required models on startup.

    Returns:
        Dictionary mapping model names to (tokenizer, model) tuples
    """
    global _models_cache, _models_loaded

    if _models_loaded:
        logger.info("Models already loaded, returning cached instances")
        return _models_cache

    settings = get_settings()
    device = settings.device

    logger.info(f"Starting model loading on {device}...")

    # Load ARBERTv2 (MASSIVE 60-class)
    try:
        _models_cache["arbertv2"] = load_model(settings.arbertv2_path, device)
    except Exception as e:
        logger.error(f"Failed to load ARBERTv2: {e}")
        raise

    # Load Kandil7
    try:
        _models_cache["kandil7"] = load_model(settings.kandil7_path, device)
    except Exception as e:
        logger.error(f"Failed to load Kandil7: {e}")
        raise

    _models_loaded = True
    logger.info("All models loaded successfully")
    return _models_cache


def get_model(model_name: str) -> Tuple[Any, PreTrainedModel]:
    """
    Get a loaded model by name.

    Args:
        model_name: "arbertv2" or "kandil7"

    Returns:
        Tuple of (tokenizer, model)
    """
    if not _models_loaded:
        load_all_models()

    if model_name not in _models_cache:
        raise ValueError(f"Model '{model_name}' not loaded. Available: {list(_models_cache.keys())}")

    return _models_cache[model_name]


def is_ready() -> bool:
    """Check if all models are loaded and ready."""
    return _models_loaded and len(_models_cache) == 2


def get_model_info() -> Dict[str, Any]:
    """Get information about loaded models."""
    if not _models_loaded:
        return {
            "status": "not_loaded",
            "models": {}
        }

    info = {"status": "ready", "models": {}}
    for name, (tokenizer, model) in _models_cache.items():
        info["models"][name] = {
            "model_type": model.config.model_type if hasattr(model.config, "model_type") else "unknown",
            "num_labels": model.config.num_labels if hasattr(model.config, "num_labels") else "unknown",
            "device": str(next(model.parameters()).device),
        }
    return info


def predict(model_name: str, text: str, max_length: int) -> Tuple[str, float]:
    """
    Run inference on a model.

    Args:
        model_name: "arbertv2" or "kandil7"
        text: Input text
        max_length: Maximum sequence length

    Returns:
        Tuple of (predicted_label, confidence)
    """
    tokenizer, model = get_model(model_name)
    device = next(model.parameters()).device

    enc = tokenizer(
        [text],
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
        padding=True
    )
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        logits = model(**enc).logits
        probs = logits.softmax(-1)[0]
        idx = int(probs.argmax())
        confidence = float(probs[idx])
        label = model.config.id2label[idx]

    return label, confidence