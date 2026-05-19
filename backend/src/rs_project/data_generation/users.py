"""Generate synthetic user profiles -> datasets/users.csv"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_COUNTRIES = ["US", "UK", "IN", "BR", "DE", "FR", "CA", "AU"]
_GENDERS = ["M", "F", "Other"]
_GENDER_P = [0.48, 0.48, 0.04]


def generate_users(num_users: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "user_id": np.arange(num_users),
        "age": rng.integers(18, 70, size=num_users),
        "gender": rng.choice(_GENDERS, size=num_users, p=_GENDER_P),
        "country": rng.choice(_COUNTRIES, size=num_users),
    })


def save_users(num_users: int, path: Path, seed: int = 42) -> pd.DataFrame:
    df = generate_users(num_users, seed)
    df.to_csv(path, index=False)
    print(f"Saved {len(df):,} users → {path}")
    return df
