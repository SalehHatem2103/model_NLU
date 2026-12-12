"""
SANAD NLU API Configuration
"""
import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # API Configuration
    api_title: str = "SANAD NLU API"
    api_version: str = "1.0.0"
    api_description: str = "Hybrid NLU API for SANAD - Arabic healthcare assistant"

    # Server Configuration
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    reload: bool = False

    # Model Paths
    models_dir: str = str(Path(__file__).parent.parent / "models")
    arbertv2_path: str = str(Path(__file__).parent.parent / "models/ARBERTv2_C_inv_freq")
    kandil7_path: str = str(Path(__file__).parent.parent / "models/kandil7_marbert")

    # Model Loading
    device: str = "cpu"  # "cpu" or "cuda"
    max_seq_length_massive: int = 48
    max_seq_length_kandil7: int = 32

    # Security
    api_key: Optional[str] = None  # Set in production
    cors_origins: str = "*"  # Comma-separated list

    # Logging
    log_level: str = "INFO"
    log_format: str = "json"

    # Request Processing
    request_timeout: int = 30
    max_request_size: int = 1024 * 1024  # 1MB

    # Health Check
    health_check_interval: int = 30

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


# Export commonly used settings
settings = get_settings()