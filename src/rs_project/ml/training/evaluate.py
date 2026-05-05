from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rs_project.ml.models.two_stage import TwoStageRecommender


def evaluate_recommender(
    data_dir: Path,
    model_path: Path,
    k: int = 12,
    max_users: int = 100,
) -> dict[str, float]:
    videos = pd.read_csv(data_dir / "videos.csv")
    users = pd.read_csv(data_dir / "users.csv")
    interactions = pd.read_csv(data_dir / "interactions.csv")
    interactions["timestamp"] = pd.to_datetime(interactions["timestamp"])

    serving_metrics = _evaluate_saved_serving_model(videos, users, interactions, model_path, k, max_users)
    temporal_metrics = _evaluate_clean_temporal_split(videos, users, interactions, k, max_users)
    return {**serving_metrics, **temporal_metrics}


def _evaluate_saved_serving_model(
    videos: pd.DataFrame,
    users: pd.DataFrame,
    interactions: pd.DataFrame,
    model_path: Path,
    k: int,
    max_users: int,
) -> dict[str, float]:
    model = TwoStageRecommender.load(model_path)
    video_topics = videos.set_index("video_id")["topic"]
    scores = []
    topic_hits = []
    novelty = []
    coverage_ids = set()
    diversity = []

    users_eval = users["user_id"].head(max_users).tolist()
    for user_id in users_eval:
        user = users[users["user_id"] == user_id].iloc[0]
        recs = model.recommend(user_id, k=k)
        if not recs:
            continue
        rec_ids = [rec.video_id for rec in recs]
        coverage_ids.update(rec_ids)
        scores.extend([rec.score for rec in recs])
        topic_hits.append(float((video_topics.loc[rec_ids] == user["primary_topic"]).mean()))
        seen = set(interactions.loc[interactions["user_id"] == user_id, "video_id"].astype(str))
        novelty.append(float(np.mean([video_id not in seen for video_id in rec_ids])))
        diversity.append(float(video_topics.loc[rec_ids].nunique() / max(len(rec_ids), 1)))

    return {
        "users_evaluated": float(len(users_eval)),
        "avg_recommendation_score": float(np.mean(scores)) if scores else 0.0,
        "primary_topic_hit_rate_at_k": float(np.mean(topic_hits)) if topic_hits else 0.0,
        "novelty_at_k": float(np.mean(novelty)) if novelty else 0.0,
        "catalog_coverage_at_k": float(len(coverage_ids) / max(len(videos), 1)),
        "topic_diversity_at_k": float(np.mean(diversity)) if diversity else 0.0,
    }


def _evaluate_clean_temporal_split(
    videos: pd.DataFrame,
    users: pd.DataFrame,
    interactions: pd.DataFrame,
    k: int,
    max_users: int,
) -> dict[str, float]:
    if interactions.empty:
        return _empty_temporal_metrics()

    cutoff = interactions["timestamp"].quantile(0.80)
    train_interactions = interactions[interactions["timestamp"] <= cutoff].copy()
    future_interactions = interactions[interactions["timestamp"] > cutoff].copy()
    if train_interactions.empty or future_interactions.empty:
        return _empty_temporal_metrics(cutoff)

    eligible_users = _eligible_temporal_users(train_interactions, future_interactions, max_users)
    if not eligible_users:
        return _empty_temporal_metrics(cutoff)

    temporal_model = TwoStageRecommender(
        embedding_dim=48,
        retrieval_epochs=1,
        ranking_epochs=1,
        batch_size=512,
        max_train_pairs=80_000,
        max_negatives_per_positive=4,
        use_bert_if_available=False,
    )
    temporal_model.fit(videos, users, train_interactions)

    hits = []
    reciprocal_ranks = []
    no_future_violations = 0
    publish_lookup = pd.to_datetime(videos.set_index("video_id")["publish_date"])

    for user_id in eligible_users:
        history = train_interactions[train_interactions["user_id"] == user_id].sort_values("timestamp")
        target = (
            future_interactions[future_interactions["user_id"] == user_id]
            .sort_values("timestamp")
            .iloc[0]
        )
        recs = temporal_model.recommend_for_history(
            user_id=user_id,
            history_video_ids=history["video_id"].astype(str).tolist(),
            timestamp=target["timestamp"],
            k=k,
            candidate_k=max(200, k * 20),
            exclude_history=True,
        )
        rec_ids = [rec.video_id for rec in recs]
        target_id = str(target["video_id"])
        hits.append(float(target_id in rec_ids))
        reciprocal_ranks.append(
            1.0 / (rec_ids.index(target_id) + 1) if target_id in rec_ids else 0.0
        )
        as_of = pd.Timestamp(target["timestamp"]).normalize()
        no_future_violations += int((publish_lookup.loc[rec_ids] > as_of).sum()) if rec_ids else 0

    metrics = {
        "temporal_cutoff_timestamp": cutoff.isoformat(),
        "clean_temporal_users_evaluated": float(len(eligible_users)),
        "clean_next_watch_hit_rate_at_k": float(np.mean(hits)) if hits else 0.0,
        "clean_next_watch_mrr_at_k": float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0,
        "temporal_future_publish_violations": float(no_future_violations),
    }
    metrics["next_watch_hit_rate_at_k"] = metrics["clean_next_watch_hit_rate_at_k"]
    metrics["next_watch_mrr_at_k"] = metrics["clean_next_watch_mrr_at_k"]
    return metrics


def _eligible_temporal_users(
    train_interactions: pd.DataFrame,
    future_interactions: pd.DataFrame,
    max_users: int,
) -> list[str]:
    train_users = set(train_interactions["user_id"].astype(str))
    future_users = future_interactions["user_id"].astype(str)
    eligible = [user_id for user_id in future_users.drop_duplicates().tolist() if user_id in train_users]
    return eligible[:max_users]


def _empty_temporal_metrics(cutoff: pd.Timestamp | None = None) -> dict[str, float]:
    return {
        "temporal_cutoff_timestamp": cutoff.isoformat() if cutoff is not None else "",
        "clean_temporal_users_evaluated": 0.0,
        "clean_next_watch_hit_rate_at_k": 0.0,
        "clean_next_watch_mrr_at_k": 0.0,
        "temporal_future_publish_violations": 0.0,
        "next_watch_hit_rate_at_k": 0.0,
        "next_watch_mrr_at_k": 0.0,
    }
