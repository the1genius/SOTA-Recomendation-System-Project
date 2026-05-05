from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    data_dir: Path = Path("data/processed")
    artifact_dir: Path = Path("artifacts")
    model_path: Path = Path("artifacts/recommender.joblib")
    youtube_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("RS_YOUTUBE_API_KEY", "YOUTUBE_API_KEY"),
    )

    model_config = SettingsConfigDict(env_prefix="RS_", env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.artifact_dir.mkdir(parents=True, exist_ok=True)
    return settings
