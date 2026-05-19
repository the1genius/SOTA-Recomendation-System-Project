"""Generate synthetic user-video interactions -> datasets/interactions.csv"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_interactions(
    num_users: int,
    num_videos: int,
    num_interactions: int,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    has_rating = rng.random(size=num_interactions) < 0.3
    return pd.DataFrame({
        "user_id": rng.integers(0, num_users, size=num_interactions),
        "video_id": rng.integers(0, num_videos, size=num_interactions),
        # beta(2,5) skews toward low watch fractions (realistic drop-off)
        "watch_fraction": rng.beta(2, 5, size=num_interactions).round(2),
        "liked": (rng.random(size=num_interactions) < 0.15).astype(int),
        # -1 means no explicit rating
        "rating": np.where(has_rating, rng.integers(1, 6, size=num_interactions), -1),
    })


def save_interactions(
    num_users: int,
    num_videos: int,
    num_interactions: int,
    path: Path,
    seed: int = 42,
) -> pd.DataFrame:
    df = generate_interactions(num_users, num_videos, num_interactions, seed)
    df.to_csv(path, index=False)
    print(f"Saved {len(df):,} interactions → {path}")
    return df
