"""Generate synthetic video catalog -> datasets/videos.csv"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_TOPICS = ["Tech", "Science", "Gaming", "Fitness", "Music", "Education"]
_LANGUAGES = ["en", "es", "hi", "pt", "de", "fr", "ja", "ko"]

_TITLE_TEMPLATES = {
    "Tech": [
        "I built {thing} in {days} days",
        "{thing}: The Complete Guide",
        "Why {thing} is changing everything",
        "How to master {thing} from scratch",
        "{thing} explained in 10 minutes",
    ],
    "Science": [
        "The science of {thing}",
        "What happens when {thing}?",
        "{thing} — Mind-blowing facts",
        "Scientists discovered {thing}",
        "How {thing} actually works",
    ],
    "Gaming": [
        "{thing} — Full playthrough",
        "I spent 100 hours in {thing}",
        "Ultimate {thing} tips & tricks",
        "{thing} is the best game of the year",
        "Ranking every {thing} level",
    ],
    "Fitness": [
        "{days}-day {thing} transformation",
        "The ultimate {thing} workout",
        "I tried {thing} for {days} days",
        "{thing} mistakes everyone makes",
        "Beginner's guide to {thing}",
    ],
    "Music": [
        "{thing} — Official video",
        "Reacting to {thing} for the first time",
        "Playing {thing} on piano",
        "Lo-fi {thing} mix — {duration}",
        "{thing} cover (acoustic)",
    ],
    "Education": [
        "Learn {thing} in {days} minutes",
        "{thing} crash course",
        "Everything you need to know about {thing}",
        "{thing} for beginners",
        "The history of {thing}",
    ],
}

_THINGS = {
    "Tech": ["Python", "AI", "React", "Kubernetes", "LLMs", "a recommender system", "neural nets"],
    "Science": ["black holes", "quantum computing", "CRISPR", "dark matter", "the Fermi paradox"],
    "Gaming": ["Minecraft", "Elden Ring", "this indie gem", "the new DLC", "speedrunning"],
    "Fitness": ["HIIT", "cold exposure", "this diet", "calisthenics", "intermittent fasting"],
    "Music": ["this track", "the new album", "jazz improvisation", "lo-fi hip hop", "this chord progression"],
    "Education": ["calculus", "history", "economics", "philosophy", "this concept"],
}

_CHANNEL_SUFFIXES = ["TV", "Channel", "Hub", "Studio", "Media", "World", "Zone", "Daily", "Pro", "Lab"]


def _make_title(rng: np.random.Generator, topic: str) -> str:
    template = rng.choice(_TITLE_TEMPLATES[topic])
    thing = rng.choice(_THINGS[topic])
    days = int(rng.integers(7, 90))
    duration = rng.choice(["1 hour", "2 hours", "30 minutes"])
    return template.format(thing=thing, days=days, duration=duration)


def generate_videos(num_videos: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    topics = rng.choice(_TOPICS, size=num_videos)

    titles = [_make_title(rng, t) for t in topics]
    channel_ids = rng.integers(0, num_videos // 10 + 1, size=num_videos)
    channel_names = [f"Creator{cid}{rng.choice(_CHANNEL_SUFFIXES)}" for cid in channel_ids]

    return pd.DataFrame({
        "video_id": np.arange(num_videos),
        "title": titles,
        "topic": topics,
        "channel_name": channel_names,
        "duration_sec": rng.integers(30, 3600, size=num_videos),
        "view_count": rng.integers(100, 10_000_000, size=num_videos),
        "upload_days_ago": rng.integers(0, 365 * 3, size=num_videos),
        "language": rng.choice(_LANGUAGES, size=num_videos),
        "click_score": rng.beta(2, 5, size=num_videos).round(4),
        "watch_score": rng.beta(3, 4, size=num_videos).round(4),
        "thumbnail_url": "",
    })


def save_videos(num_videos: int, path: Path, seed: int = 42) -> pd.DataFrame:
    df = generate_videos(num_videos, seed)
    df.to_csv(path, index=False)
    print(f"Saved {len(df):,} videos → {path}")
    return df
