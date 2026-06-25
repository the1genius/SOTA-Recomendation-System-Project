"""Generate the synthetic video catalog."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from rs_project.data_generation.constants import (
    DAYS_WINDOW,
    RECENCY_HALF_LIFE,
    START_DATE,
    TOPIC_NAMES,
    TOPIC_WEIGHTS,
)

_ROOT = Path(__file__).resolve().parents[4]
_DEFAULT_PLAYLISTS_CSV = _ROOT / "datasets" / "raw" / "playlists.csv"


def logit(p: np.ndarray | float, eps: float = 1e-6) -> float | np.ndarray:
    """
    Purpose: Transform a probability into log-odds space.
    Inputs: `p: np.ndarray | float`, `eps: float`.
    Outputs: `float | np.ndarray` value produced by the workflow.
    """
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def _channel_catalog(source: pd.DataFrame | str | Path | None = None) -> pd.DataFrame:
    """
    Purpose: Build a topic-to-channel catalog from real or fallback channel data.
    Inputs: `source: pd.DataFrame | str | Path | None`.
    Outputs: `pd.DataFrame` value produced by the workflow.
    """
    if source is None:
        source = _DEFAULT_PLAYLISTS_CSV
    raw = pd.read_csv(source) if isinstance(source, str | Path) else source.copy()

    required = {"channel's topic", "channel's name", "entretainment score"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Channel catalog is missing columns: {sorted(missing)}")

    catalog = pd.DataFrame(
        {
            "topic": raw["channel's topic"].astype(str).str.strip(),
            "channel_name": raw["channel's name"].astype(str).str.strip(),
            "entertainment_score": pd.to_numeric(
                raw["entretainment score"], errors="coerce"
            ).fillna(0.5),
        }
    )
    catalog = catalog[
        catalog["topic"].isin(TOPIC_NAMES)
        & catalog["channel_name"].ne("")
        & catalog["channel_name"].str.lower().ne("nan")
    ]
    if catalog.empty:
        raise ValueError("Channel catalog has no usable channels for TOPIC_NAMES.")
    return catalog.groupby(["topic", "channel_name"], as_index=False)["entertainment_score"].mean()


def generate_videos(
    num_videos: int,
    seed: int = 42,
    channel_catalog: pd.DataFrame | str | Path | None = None,
) -> pd.DataFrame:
    """
    Purpose: Generate synthetic video catalog rows.
    Inputs: `num_videos: int`, `seed: int`, `channel_catalog: pd.DataFrame | str | Path | None`.
    Outputs: `pd.DataFrame` value produced by the workflow.
    """
    rng = np.random.default_rng(seed)
    channels = {
        topic: group.reset_index(drop=True)
        for topic, group in _channel_catalog(channel_catalog).groupby("topic")
    }
    topic_weights = np.array([TOPIC_WEIGHTS[t] for t in TOPIC_NAMES], dtype=float)
    topic_weights /= topic_weights.sum()
    rows = []

    for video_idx in range(num_videos):
        topic = str(rng.choice(TOPIC_NAMES, p=topic_weights))
        topic_channels = channels.get(topic)
        if topic_channels is None or topic_channels.empty:
            raise ValueError(f"Channel catalog has no channels for topic {topic!r}.")
        channel_row = topic_channels.iloc[int(rng.integers(len(topic_channels)))]
        channel = str(channel_row["channel_name"])

        tier = rng.random()
        if tier < 0.60:
            days_before_start = int(rng.integers(91, 731))
        elif tier < 0.85:
            days_before_start = int(rng.integers(14, 91))
        else:
            days_before_start = int(rng.integers(-(DAYS_WINDOW - 5), 14))

        publish_date = START_DATE - timedelta(days=days_before_start)
        age_days_at_start = days_before_start

        duration = int(rng.integers(60, 600) if rng.random() < 0.4 else rng.integers(600, 3600))
        view_count = int(min(rng.pareto(1.2) * 5_000 + 100, 50_000_000))

        base_quality = float(rng.beta(4, 3))
        ctr = float(np.clip(rng.normal(0.06 + 0.04 * base_quality, 0.025), 0.02, 0.15))
        avd_fraction = float(np.clip(rng.normal(0.45 + 0.25 * base_quality, 0.12), 0.05, 0.95))
        avd_seconds = int(avd_fraction * duration)

        quality_score = float(
            np.clip(
                0.4 * base_quality
                + 0.35 * avd_fraction
                + 0.15 * (ctr / 0.15)
                + 0.10 * rng.random(),
                0,
                1,
            )
        )
        entertainment_score = float(
            np.clip(
                rng.normal(float(channel_row["entertainment_score"]), 0.12),
                0.0,
                1.0,
            )
        )
        recency_at_start = float(np.exp(-np.log(2) * max(age_days_at_start, 0) / RECENCY_HALF_LIFE))

        rows.append(
            {
                "video_id": video_idx,
                "channel_name": channel,
                "topic": topic,
                "title": f"{topic} Video {video_idx}",
                "description": f"A {topic.lower()} video from {channel}.",
                "duration_sec": duration,
                "view_count": view_count,
                "ctr": round(ctr, 4),
                "avd_sec": avd_seconds,
                "avd_fraction": round(avd_fraction, 3),
                "entertainment_score": round(entertainment_score, 3),
                "publish_date": publish_date.strftime("%Y-%m-%d"),
                "click_score": round(ctr, 4),
                "watch_score": round(avd_fraction, 3),
                "thumbnail_url": "",
                "age_days_at_start": age_days_at_start,
                "quality_score": round(quality_score, 3),
                "pop_score": 0.0,
                "recency_at_start": round(recency_at_start, 4),
                "ctr_logit": round(float(logit(ctr)), 4),
            }
        )

    df = pd.DataFrame(rows)
    df["pop_score"] = df["view_count"].rank(pct=True).round(4)
    return df
