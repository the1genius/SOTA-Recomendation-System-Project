import pandas as pd

from rs_project.pipeline.generate_dataset import SyntheticDatasetGenerator
from rs_project.pipeline.synthetic_config import TOPIC_NAMES, TRAINING_VIDEO_COLUMNS, SyntheticConfig


def test_synthetic_dataset_respects_publish_causality_and_stable_topics():
    videos, users, interactions = SyntheticDatasetGenerator(
        SyntheticConfig(num_videos=60, num_users=25, avg_sessions=3, avg_session_len=3)
    ).generate()

    pref_topics = [col.replace("pref_", "") for col in users.columns if col.startswith("pref_")]
    assert pref_topics == TOPIC_NAMES
    assert videos["concepts"].isna().sum() == 0
    assert users["user_concepts"].isna().sum() == 0

    merged = interactions.merge(videos[["video_id", "publish_date"]], on="video_id")
    assert (pd.to_datetime(merged["timestamp"]) >= pd.to_datetime(merged["publish_date"])).all()


def test_can_generate_users_and_interactions_around_existing_catalog():
    videos, _, _ = SyntheticDatasetGenerator(
        SyntheticConfig(num_videos=50, num_users=10, avg_sessions=2, avg_session_len=3)
    ).generate()
    real_like_catalog = videos[TRAINING_VIDEO_COLUMNS]
    generator = SyntheticDatasetGenerator(
        SyntheticConfig(num_videos=50, num_users=20, avg_sessions=2, avg_session_len=3)
    )

    videos_debug, users, interactions = generator.generate_from_videos(real_like_catalog)

    assert set(TRAINING_VIDEO_COLUMNS).issubset(videos_debug.columns)
    assert {"quality_score", "pop_score", "ctr_logit"}.issubset(videos_debug.columns)
    assert len(users) == 20
    assert len(interactions) > 0


def test_dynamic_real_catalog_topics_can_include_hyphens():
    videos = pd.DataFrame(
        [
            {
                "video_id": "chess_1",
                "channel_name": "Chess Channel",
                "topic": "Chess",
                "concepts": "openings",
                "title": "Chess openings",
                "description": "Chess lesson",
                "duration_sec": 600,
                "view_count": 10000,
                "ctr": 0.08,
                "avd_sec": 360,
                "avd_fraction": 0.6,
                "entertainment_score": 0.5,
                "publish_date": "2024-01-01",
                "thumbnail_url": "https://example.com/chess.jpg",
            },
            {
                "video_id": "math_1",
                "channel_name": "Math Channel",
                "topic": "Math-Science",
                "concepts": "math",
                "title": "Calculus explained",
                "description": "Math lesson",
                "duration_sec": 700,
                "view_count": 12000,
                "ctr": 0.07,
                "avd_sec": 420,
                "avd_fraction": 0.6,
                "entertainment_score": 0.4,
                "publish_date": "2024-01-01",
                "thumbnail_url": "https://example.com/math.jpg",
            },
            {
                "video_id": "cook_1",
                "channel_name": "Cooking Channel",
                "topic": "Cooking",
                "concepts": "recipe",
                "title": "Pasta",
                "description": "Cooking lesson",
                "duration_sec": 500,
                "view_count": 9000,
                "ctr": 0.09,
                "avd_sec": 300,
                "avd_fraction": 0.6,
                "entertainment_score": 0.8,
                "publish_date": "2024-01-01",
                "thumbnail_url": "https://example.com/cook.jpg",
            },
        ]
    )
    generator = SyntheticDatasetGenerator(
        SyntheticConfig(num_users=12, avg_sessions=2, avg_session_len=3)
    )

    _, users, interactions = generator.generate_from_videos(videos)

    assert {"pref_Chess", "pref_Math-Science", "pref_Cooking"}.issubset(users.columns)
    assert len(interactions) > 0
