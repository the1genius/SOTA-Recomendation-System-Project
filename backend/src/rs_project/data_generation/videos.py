"""Generate synthetic video catalog -> datasets/videos.csv"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_GENRES = ["music", "sports", "news", "comedy", "education", "gaming", "beauty", "cooking", "tech", "travel"]
_LANGUAGES = ["en", "es", "hi", "pt", "de", "fr", "ja", "ko"]


def generate_videos(num_videos: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "video_id": np.arange(num_videos),
        "genre": rng.choice(_GENRES, size=num_videos),
        "duration_sec": rng.integers(15, 3600, size=num_videos),
        "upload_days_ago": rng.integers(0, 365 * 3, size=num_videos),
        "language": rng.choice(_LANGUAGES, size=num_videos),
    })


def save_videos(num_videos: int, path: Path, seed: int = 42) -> pd.DataFrame:
    df = generate_videos(num_videos, seed)
    df.to_csv(path, index=False)
    print(f"Saved {len(df):,} videos → {path}")
    return df
