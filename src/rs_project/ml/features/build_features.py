from __future__ import annotations

import numpy as np
import pandas as pd

from rs_project.pipeline.synthetic_config import TOPIC_NAMES


def parse_concepts(raw: str) -> set[str]:
    if pd.isna(raw) or raw in {"", "none"}:
        return set()
    return set(str(raw).split("|"))


def video_text(videos: pd.DataFrame) -> pd.Series:
    return (
        videos["title"].fillna("")
        + " "
        + videos["topic"].fillna("")
        + " "
        + videos["channel_name"].fillna("")
        + " "
        + videos["concepts"].fillna("").str.replace("|", " ", regex=False)
    )


def minmax(values: np.ndarray) -> np.ndarray:
    values = values.astype(float)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros_like(values, dtype=float)
    clean = values.copy()
    clean[~finite] = np.nanmin(clean[finite])
    span = np.nanmax(clean) - np.nanmin(clean)
    if span <= 1e-9:
        return np.zeros_like(clean, dtype=float)
    return (clean - np.nanmin(clean)) / span


def topic_pref_columns() -> list[str]:
    return [f"pref_{topic}" for topic in TOPIC_NAMES]


def recency_score(publish_dates: pd.Series, now: pd.Timestamp | None = None, half_life_days: int = 60) -> np.ndarray:
    now = now or pd.Timestamp.utcnow().tz_localize(None)
    dates = pd.to_datetime(publish_dates)
    age_days = (now - dates).dt.days.clip(lower=0)
    return np.exp(-np.log(2) * age_days / half_life_days).to_numpy()
