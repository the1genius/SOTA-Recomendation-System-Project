"""Generate synthetic user profiles -> datasets/users.csv"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_USER_TYPES = ["generalist", "specialist", "trend_follower"]
_USER_TYPE_P = [0.5, 0.3, 0.2]
_WATCHER_TYPES = ["passive", "active", "binger"]
_TOPICS = ["Tech", "Science", "Gaming", "Fitness", "Music", "Education"]
_COUNTRIES = ["US", "UK", "IN", "BR", "DE", "FR", "CA", "AU"]
_GENDERS = ["M", "F", "Other"]
_GENDER_P = [0.48, 0.48, 0.04]


def generate_users(num_users: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    user_types = rng.choice(_USER_TYPES, size=num_users, p=_USER_TYPE_P)
    primary_topics = rng.choice(_TOPICS, size=num_users)

    # Per-topic preference weights; specialists concentrate mass on primary topic
    prefs = rng.dirichlet(np.ones(len(_TOPICS)), size=num_users)
    for i, (utype, ptopic) in enumerate(zip(user_types, primary_topics)):
        if utype == "specialist":
            idx = _TOPICS.index(ptopic)
            boost = rng.uniform(0.4, 0.7)
            prefs[i] = (1 - boost) * prefs[i]
            prefs[i, idx] += boost

    pref_cols = {f"pref_{t}": prefs[:, j].round(4) for j, t in enumerate(_TOPICS)}

    df = pd.DataFrame({
        "user_id": np.arange(num_users),
        "age": rng.integers(18, 70, size=num_users),
        "gender": rng.choice(_GENDERS, size=num_users, p=_GENDER_P),
        "country": rng.choice(_COUNTRIES, size=num_users),
        "user_type": user_types,
        "watcher_type": rng.choice(_WATCHER_TYPES, size=num_users),
        "primary_topic": primary_topics,
        **pref_cols,
    })
    return df


def save_users(num_users: int, path: Path, seed: int = 42) -> pd.DataFrame:
    df = generate_users(num_users, seed)
    df.to_csv(path, index=False)
    print(f"Saved {len(df):,} users → {path}")
    return df
