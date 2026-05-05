from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Recommendation:
    video_id: str
    score: float
    click_score: float
    like_score: float
    watch_score: float
    reason: str
