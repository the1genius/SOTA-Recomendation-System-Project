"""Application configuration — reads from environment / .env file."""
from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root (rs-project/)
_ROOT = Path(__file__).parent.parent.parent.parent


class Settings(BaseSettings):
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
    num_videos: int = 50_000
    num_interactions: int = 500_000
    random_seed: int = 42

    # Training
    embedding_dim: int = 64
    batch_size: int = 256
    epochs: int = 10
    learning_rate: float = 1e-3
    device: str = "cpu"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    top_k: int = 20

    # YouTube Data API v3 (optional — needed for youtube_fetch)
    youtube_api_key: str = ""

    # Gemini (optional — needed for embed_videos and content_based recommender)
    gemini_api_key: str = ""
    gemini_embed_model: str = "models/text-embedding-004"


settings = Settings()
