"""Application configuration from environment or .env."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root (rs-project/)
_ROOT = Path(__file__).parent.parent.parent.parent


class Settings(BaseSettings):
    """
    Purpose: Define filesystem, training, and service configuration loaded from environment variables.
    Inputs: Declared fields: `model_config`, `datasets_dir`, `artifacts_dir`, `num_users`, `num_interactions`, `random_seed`, `synthetic_num_users`, `synthetic_num_videos`, `embedding_dim`, `batch_size`, `epochs`, `learning_rate`, `weight_decay`, `early_stopping_patience`, `early_stopping_min_delta`, `device`, `api_host`, `api_port`, `top_k`, `youtube_api_key`, `embedding_provider`, `local_embed_model`, `gemini_api_key`, `gemini_embed_model`, `gemini_embed_rpm`.
    Outputs: Instances of `Settings` for use in application configuration.
    """
    model_config = SettingsConfigDict(
        env_file=str(_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths
    datasets_dir: Path = _ROOT / "datasets" / "processed"
    artifacts_dir: Path = _ROOT / "artifacts"

    # Data generation
    num_users: int = 10_000
    num_interactions: int = 500_000
    random_seed: int = 42
    synthetic_num_users: int = 1_000
    synthetic_num_videos: int = 500

    # Training
    embedding_dim: int = 64
    batch_size: int = 256
    epochs: int = 100
    learning_rate: float = 5e-3
    weight_decay: float = 1e-4
    early_stopping_patience: int = 3
    early_stopping_min_delta: float = 1e-4
    device: str = "auto"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    top_k: int = 20

    # YouTube Data API v3, optional for youtube_fetch.
    youtube_api_key: str = ""

    # Content embeddings. Local is the demo-friendly default; Gemini remains optional.
    embedding_provider: str = "local"
    local_embed_model: str = "local-semantic-hybrid-v1"

    # Gemini, optional unless EMBEDDING_PROVIDER=gemini.
    gemini_api_key: str = ""
    gemini_embed_model: str = "models/gemini-embedding-2"
    gemini_embed_rpm: int = 80


settings = Settings()
