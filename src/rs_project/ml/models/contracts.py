from __future__ import annotations

import pandas as pd


FORBIDDEN_VIDEO_COLUMNS = {
    "quality_score",
    "pop_score",
    "recency_at_start",
    "ctr_logit",
    "age_days_at_start",
    "concept_set",
}

REQUIRED_VIDEO_COLUMNS = {
    "video_id",
    "channel_name",
    "topic",
    "concepts",
    "title",
    "duration_sec",
    "view_count",
    "ctr",
    "avd_fraction",
    "entertainment_score",
    "publish_date",
}

REQUIRED_USER_COLUMNS = {
    "user_id",
    "user_type",
    "watcher_type",
    "primary_topic",
    "entertainment_pref",
    "user_concepts",
}

REQUIRED_INTERACTION_COLUMNS = {
    "user_id",
    "video_id",
    "timestamp",
    "watch_fraction",
    "liked",
    "neg_video_ids",
    "candidate_pool_size",
}


def infer_topic_names(videos: pd.DataFrame, users: pd.DataFrame) -> list[str]:
    if "topic" in videos.columns:
        topics = videos["topic"].dropna().astype(str).drop_duplicates().tolist()
        if topics:
            return topics
    return [column.removeprefix("pref_") for column in users.columns if column.startswith("pref_")]
