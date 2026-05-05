from rs_project.ml.models.two_stage import TwoStageRecommender
from rs_project.pipeline.generate_dataset import SyntheticDatasetGenerator
from rs_project.pipeline.synthetic_config import SyntheticConfig, TRAINING_VIDEO_COLUMNS


def test_deep_recommender_trains_and_recommends_on_tiny_dataset():
    videos, users, interactions = SyntheticDatasetGenerator(
        SyntheticConfig(num_videos=45, num_users=20, avg_sessions=2, avg_session_len=3)
    ).generate()
    videos = videos[TRAINING_VIDEO_COLUMNS]
    model = TwoStageRecommender(
        embedding_dim=16,
        retrieval_epochs=1,
        ranking_epochs=1,
        batch_size=128,
        max_train_pairs=2_000,
        max_negatives_per_positive=3,
        use_bert_if_available=False,
    )

    metrics = model.fit(videos, users, interactions)
    recs = model.recommend(users.iloc[0]["user_id"], k=3)
    history = interactions[interactions["user_id"] == users.iloc[0]["user_id"]].sort_values("timestamp")
    prefix_recs = model.recommend_for_history(
        users.iloc[0]["user_id"],
        history.iloc[:-1]["video_id"].tolist(),
        k=3,
    )
    contract = model.feature_contract()

    assert metrics["train_rows"] > 0
    assert metrics["retrieval_train_pairs"] > 0
    assert metrics["ann_backend"] in {"faiss.IndexFlatIP", "numpy-exact"}
    assert len(recs) > 0
    assert len(prefix_recs) > 0
    assert "quality_score" in contract["forbidden_video_columns"]
    assert set(contract["topic_names"]) == set(videos["topic"].unique())
    assert all(0.0 <= rec.click_score <= 1.0 for rec in recs)


def test_deep_recommender_rejects_video_debug_columns():
    videos, users, interactions = SyntheticDatasetGenerator(
        SyntheticConfig(num_videos=35, num_users=15, avg_sessions=2, avg_session_len=3)
    ).generate()
    model = TwoStageRecommender(
        embedding_dim=12,
        retrieval_epochs=1,
        ranking_epochs=1,
        batch_size=64,
        max_train_pairs=1_000,
        use_bert_if_available=False,
    )

    try:
        model.fit(videos, users, interactions)
    except ValueError as exc:
        assert "quality_score" in str(exc)
    else:
        raise AssertionError("debug video columns should be rejected")


def test_recommend_for_history_filters_unpublished_videos():
    videos, users, interactions = SyntheticDatasetGenerator(
        SyntheticConfig(num_videos=45, num_users=18, avg_sessions=2, avg_session_len=3)
    ).generate()
    videos = videos[TRAINING_VIDEO_COLUMNS].copy()
    future_video_id = videos.iloc[0]["video_id"]
    videos.loc[videos.index[0], "publish_date"] = "2035-01-01"
    model = TwoStageRecommender(
        embedding_dim=12,
        retrieval_epochs=1,
        ranking_epochs=1,
        batch_size=96,
        max_train_pairs=1_500,
        max_negatives_per_positive=3,
        use_bert_if_available=False,
    )
    model.fit(videos, users, interactions)
    history = interactions[interactions["user_id"] == users.iloc[0]["user_id"]].sort_values("timestamp")

    recs = model.recommend_for_history(
        users.iloc[0]["user_id"],
        history.iloc[:-1]["video_id"].tolist(),
        timestamp="2024-12-01",
        k=20,
        candidate_k=200,
        exclude_history=True,
    )

    assert future_video_id not in [rec.video_id for rec in recs]
