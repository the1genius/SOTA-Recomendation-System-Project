"""Serving models and recommendation service used by the FastAPI layer."""

from __future__ import annotations

import pickle
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
import torch
from fastapi import HTTPException
from pydantic import BaseModel

from rs_project.config import settings
from rs_project.model.content_based import ContentBasedRetriever

HYBRID_MODEL_NAME = "hybrid"
MTL_RANK_TASKS = ("ctr", "avd", "like_probability")
DEFAULT_DEMO_K = 60
CONTENT_SCORE_POOL_MIN = 100
CONTENT_SCORE_POOL_MULTIPLIER = 2
TOP_ROW_SIZE = 4
PROFILE_RECENT_BLEND = 0.22
RECENT_TOPIC_DECAY = 0.62
LAST_TOPIC_MIN_ITEMS = 4
RECENT_TOPIC_MIN_ITEMS = 2


class HistoryItem(BaseModel):
    """
    Purpose: Describe one item in a user history API response.
    Inputs: Declared fields: `session_id`, `timestamp`, `video_id`, `title`, `topic`, `thumbnail_url`, `watch_fraction`.
    Outputs: Instances of `HistoryItem` for use in runtime recommendation serving.
    """
    session_id: str
    timestamp: str
    video_id: int
    title: str
    topic: str
    thumbnail_url: str
    watch_fraction: float


class UserDetail(BaseModel):
    """
    Purpose: Describe the user-detail API response payload.
    Inputs: Declared fields: `user`, `recent_history`.
    Outputs: Instances of `UserDetail` for use in runtime recommendation serving.
    """
    user: dict[str, Any]
    recent_history: list[HistoryItem]


class VideoItem(BaseModel):
    """
    Purpose: Describe one recommended or historical video in API responses.
    Inputs: Declared fields: `video_id`, `title`, `topic`, `channel_name`, `duration_sec`, `view_count`, `click_score`, `watch_score`, `like_probability`, `thumbnail_url`.
    Outputs: Instances of `VideoItem` for use in runtime recommendation serving.
    """
    video_id: int
    title: str
    topic: str
    channel_name: str
    duration_sec: int
    view_count: int
    click_score: float
    watch_score: float
    like_probability: float = 0.0
    thumbnail_url: str


class RecommendResponse(BaseModel):
    """
    Purpose: Describe a recommendation response for one user.
    Inputs: Declared fields: `user_id`, `items`.
    Outputs: Instances of `RecommendResponse` for use in runtime recommendation serving.
    """
    user_id: int
    items: list[VideoItem]


class SessionRecommendRequest(BaseModel):
    """
    Purpose: Describe the POST body for session-based recommendation requests.
    Inputs: Declared fields: `session`, `watch_fractions`, `model_name`, `k`.
    Outputs: Instances of `SessionRecommendRequest` for use in runtime recommendation serving.
    """
    session: list[int]
    watch_fractions: list[float] | None = None
    model_name: str = "content_based"
    k: int = settings.top_k


class RecommendationService:
    """
    Purpose: Coordinate loaded data, models, fallback logic, and response shaping.
    Inputs: Constructor arguments documented on `__init__`, or subclass implementations.
    Outputs: Instances of `RecommendationService` for use in runtime recommendation serving.
    """
    def __init__(self) -> None:
        """
        Purpose: Initialize `RecommendationService` with its configuration and cached state.
        Inputs: Instance or class state only; no external call arguments.
        Outputs: None; initializes instance attributes or test fixture state.
        """
        self.models: dict[str, Any] = {}
        self.users: pd.DataFrame | None = None
        self.videos: pd.DataFrame | None = None
        self.interactions: pd.DataFrame | None = None
        self.content_retriever: ContentBasedRetriever | None = None

    def load(self) -> None:
        """
        Purpose: Load persisted models and datasets into service memory.
        Inputs: Instance or class state only; no external call arguments.
        Outputs: None; performs the described mutation, orchestration, or side effect.
        """
        for name in ("two_tower", "mtl_dcn", "transformer"):
            path = settings.artifacts_dir / f"{name}.pkl"
            if path.exists():
                with open(path, "rb") as f:
                    self.models[name] = pickle.load(f)

        self.users = pd.read_csv(settings.datasets_dir / "users.csv")
        self.videos = pd.read_csv(settings.datasets_dir / "videos.csv")
        self.interactions = pd.read_csv(settings.datasets_dir / "interactions.csv")

        emb_path = settings.datasets_dir / "video_embeddings.npy"
        ids_path = settings.datasets_dir / "video_embedding_ids.npy"
        if emb_path.exists() and ids_path.exists():
            self.content_retriever = ContentBasedRetriever(
                emb_path, ids_path, settings.datasets_dir / "videos.csv"
            )

    def clear(self) -> None:
        """
        Purpose: Release loaded service models and dataframes.
        Inputs: Instance or class state only; no external call arguments.
        Outputs: None; performs the described mutation, orchestration, or side effect.
        """
        self.models.clear()
        self.users = self.videos = self.interactions = self.content_retriever = None

    def health(self) -> dict[str, Any]:
        """
        Purpose: Expose service readiness and loaded-model metadata.
        Inputs: Instance or class state only; no external call arguments.
        Outputs: `dict[str, Any]` value produced by the workflow.
        """
        extras = ["content_based"] if self.content_retriever is not None else []
        if {"two_tower", "mtl_dcn", "transformer"}.issubset(self.models):
            extras.insert(0, HYBRID_MODEL_NAME)
        return {"status": "ok", "loaded_models": list(self.models) + extras}

    def trending(self, k: int) -> RecommendResponse:
        """
        Purpose: Return high-view-count videos for anonymous or fallback discovery.
        Inputs: Instance state plus `k: int`.
        Outputs: `RecommendResponse` value produced by the workflow.
        """
        if self.videos is None:
            raise HTTPException(status_code=503, detail="Video data not loaded.")
        top = self.videos.nlargest(k, "view_count")
        return self._response(-1, top["video_id"], top["view_count"].astype(float).tolist())

    def list_users(self, limit: int = 200) -> dict:
        """
        Purpose: Return a compact list of available demo users.
        Inputs: Instance state plus `limit: int`.
        Outputs: `dict` value produced by the workflow.
        """
        if self.users is None:
            raise HTTPException(status_code=503, detail="User data not loaded.")
        cols = ["user_id", "user_type", "primary_topic"]
        rows = self.users[cols].head(limit)
        return {"items": rows.assign(user_id=rows["user_id"].astype(str)).to_dict(orient="records")}

    def get_user(self, user_id: int) -> UserDetail:
        """
        Purpose: Return one user profile with recent watch history.
        Inputs: Instance state plus `user_id: int`.
        Outputs: `UserDetail` value produced by the workflow.
        """
        if self.users is None:
            raise HTTPException(status_code=503, detail="User data not loaded.")
        if user_id < 0 or user_id >= len(self.users):
            raise HTTPException(status_code=404, detail="User not found.")

        user_row = self.users.iloc[user_id].to_dict()
        user_row["user_id"] = user_id
        history: list[HistoryItem] = []
        if self.interactions is not None and self.videos is not None:
            rows = self.interactions[self.interactions["user_id"] == user_id].sort_values(
                "timestamp", ascending=False
            )
            for _, row in rows.head(200).iterrows():
                video = self.video_item(int(row["video_id"]))
                history.append(
                    HistoryItem(
                        session_id=str(row["session_id"]),
                        timestamp=str(row["timestamp"]),
                        video_id=int(row["video_id"]),
                        title=video.title,
                        topic=video.topic,
                        thumbnail_url=video.thumbnail_url,
                        watch_fraction=float(row["watch_fraction"]),
                    )
                )
        return UserDetail(user=user_row, recent_history=history)

    def recommend(self, user_id: int, k: int, model_name: str = HYBRID_MODEL_NAME) -> RecommendResponse:
        """
        Purpose: Return model-backed recommendations for a specific user.
        Inputs: Instance state plus `user_id: int`, `k: int`, `model_name: str`.
        Outputs: `RecommendResponse` value produced by the workflow.
        """
        if model_name == HYBRID_MODEL_NAME:
            return RecommendResponse(user_id=user_id, items=self.hybrid_recommend(user_id, k))
        if model_name == "transformer":
            raise HTTPException(
                status_code=400,
                detail="Transformer requires session history. Use POST /recommend/session.",
            )

        model = self.models.get(model_name)
        if model is None:
            return self._content_or_fallback(user_id, k)

        scores = score_tensor(model.predict([user_id])).squeeze(0)
        top = topk(scores, k)
        items = [self.video_item(int(vid)) for vid in top.indices.tolist()]
        calibrate_scores(items, top.values.tolist())
        return RecommendResponse(user_id=user_id, items=items)

    def recommend_session(self, body: SessionRecommendRequest, user_id: int = 0) -> RecommendResponse:
        """
        Purpose: Return recommendations conditioned on an explicit session history.
        Inputs: Instance state plus `body: SessionRecommendRequest`, `user_id: int`.
        Outputs: `RecommendResponse` value produced by the workflow.
        """
        use_content = body.model_name == "content_based" or (
            body.model_name == "transformer"
            and self.content_retriever is not None
            and "transformer" not in self.models
        )
        if use_content:
            if self.content_retriever is None:
                raise HTTPException(
                    status_code=503,
                    detail="Content embeddings not loaded. Run embed_videos first.",
                )
            video_ids, scores = self.content_retriever.recommend_from_session(
                body.session, watch_fractions=body.watch_fractions, k=body.k
            )
            return self._response(user_id, video_ids, scores)

        model = self.models.get("transformer")
        if model is None:
            raise HTTPException(status_code=503, detail="Transformer model not loaded.")
        top = topk(model.predict({"sessions": [body.session]}).squeeze(0), body.k)
        return self._response(user_id, top.indices.tolist(), top.values.tolist())

    def video_item(self, video_id: int) -> VideoItem:
        """
        Purpose: Convert a video identifier into the API response item shape.
        Inputs: Instance state plus `video_id: int`.
        Outputs: `VideoItem` value produced by the workflow.
        """
        if self.videos is not None:
            match = self.videos[self.videos["video_id"] == video_id]
            if not match.empty:
                row = match.iloc[0]
                return VideoItem(
                    video_id=int(row["video_id"]),
                    title=str(row["title"]),
                    topic=str(row["topic"]),
                    channel_name=str(row["channel_name"]),
                    duration_sec=int(row["duration_sec"]),
                    view_count=int(row["view_count"]),
                    click_score=float(row["click_score"]),
                    watch_score=float(row["watch_score"]),
                    like_probability=float(row.get("like_probability", 0.0)),
                    thumbnail_url=str(row.get("thumbnail_url", "")),
                )
        return VideoItem(
            video_id=video_id,
            title=f"Video {video_id}",
            topic="Unknown",
            channel_name=f"Channel {video_id % 1000}",
            duration_sec=120,
            view_count=0,
            click_score=0.0,
            watch_score=0.0,
            like_probability=0.0,
            thumbnail_url="",
        )

    def hybrid_recommend(self, user_id: int, k: int) -> list[VideoItem]:
        """
        Purpose: Blend model, content, profile, recency, and quality signals into ranked items.
        Inputs: Instance state plus `user_id: int`, `k: int`.
        Outputs: `list[VideoItem]` value produced by the workflow.
        """
        session, watch_fractions = self.user_session(user_id, limit=50)
        candidates = self.scored_candidates(user_id, session, watch_fractions, k)
        if candidates.empty:
            items = self.fallback_recommend(user_id, k)
            calibrate_scores(items)
            return items

        recent = self.recent_topics(session)
        selected = self.select_balanced_candidates(candidates, user_id, recent, k)
        items = [self.video_item(int(vid)) for vid in selected["video_id"]]
        calibrate_scores(items, selected["_score"].astype(float).tolist())
        return items

    def fallback_recommend(self, user_id: int, k: int) -> list[VideoItem]:
        """
        Purpose: Build recommendations from catalog quality signals when trained models are unavailable.
        Inputs: Instance state plus `user_id: int`, `k: int`.
        Outputs: `list[VideoItem]` value produced by the workflow.
        """
        if self.videos is None:
            return [self.video_item(i) for i in range(k)]
        candidates = self.videos.copy()
        if self.interactions is not None:
            candidates = candidates[~candidates["video_id"].astype(int).isin(self.seen_video_ids(user_id))]
        if len(candidates) < k:
            candidates = self.videos.copy()
        score = (
            numeric_column(candidates, "watch_score") * 0.50
            + numeric_column(candidates, "click_score") * 0.30
            + candidates["view_count"].rank(pct=True).astype(float) * 0.20
        )
        session, _ = self.user_session(user_id, limit=50)
        ranked = candidates.assign(_score=score).sort_values("_score", ascending=False)
        selected = self.select_balanced_candidates(ranked, user_id, self.recent_topics(session), k)
        return [self.video_item(int(row["video_id"])) for _, row in selected.iterrows()]

    def user_session(self, user_id: int, limit: int = 50) -> tuple[list[int], list[float]]:
        """
        Purpose: Read the latest watched video sequence and watch fractions for a user.
        Inputs: Instance state plus `user_id: int`, `limit: int`.
        Outputs: `tuple[list[int], list[float]]` value produced by the workflow.
        """
        if self.interactions is None:
            return [], []
        rows = self.interactions[self.interactions["user_id"] == user_id]
        rows = rows.sort_values("timestamp", ascending=True).tail(limit)
        return rows["video_id"].astype(int).tolist(), rows["watch_fraction"].astype(float).tolist()

    def scored_candidates(
        self,
        user_id: int,
        session: list[int],
        watch_fractions: list[float],
        k: int,
    ) -> pd.DataFrame:
        """
        Purpose: Score eligible catalog rows using content, profile, recency, quality, and topic bonuses.
        Inputs: Instance state plus `user_id: int`, `session: list[int]`, `watch_fractions: list[float]`, `k: int`.
        Outputs: `pd.DataFrame` value produced by the workflow.
        """
        if self.videos is None:
            return pd.DataFrame()

        candidates = self.videos.copy()
        seen = self.seen_video_ids(user_id)
        unseen = candidates[~candidates["video_id"].astype(int).isin(seen)].copy()
        candidates = unseen if len(unseen) >= k else candidates.copy()

        prefs = self.user_topic_preferences(user_id)
        recent = self.recent_topics(session)
        recent_weights = {
            topic: sum(
                0.16 * (0.78**offset)
                for offset, t in enumerate(reversed(recent[-8:]))
                if t == topic
            )
            for topic in set(recent[-8:])
        }
        if recent:
            recent_weights[recent[-1]] = recent_weights.get(recent[-1], 0.0) + 0.30

        user = self.user_row(user_id)
        primary, secondary = (
            str(user.get("primary_topic", "")),
            str(user.get("secondary_topic", "")),
        )
        content_scores = self._content_scores(candidates, session, watch_fractions, k, seen)
        candidates["_quality"] = quality_scores(candidates)
        candidates["_content"] = candidates["video_id"].astype(int).map(content_scores).fillna(0.0)
        candidates["_profile"] = candidates["topic"].map(lambda topic: prefs.get(str(topic), 0.0))
        candidates["_recent"] = candidates["topic"].map(
            lambda topic: recent_weights.get(str(topic), 0.0)
        )
        candidates["_topic_bonus"] = candidates["topic"].map(
            lambda topic: (
                0.14 if str(topic) == primary else 0.06 if str(topic) == secondary else 0.0
            )
        )
        candidates["_score"] = (
            0.34 * candidates["_content"].astype(float)
            + 0.28 * candidates["_profile"].astype(float)
            + 0.22 * candidates["_recent"].astype(float)
            + 0.12 * candidates["_quality"].astype(float)
            + 0.04 * candidates["_topic_bonus"].astype(float)
        )
        return candidates.sort_values("_score", ascending=False)

    def select_balanced_candidates(
        self,
        candidates: pd.DataFrame,
        user_id: int,
        recent: list[str],
        k: int,
    ) -> pd.DataFrame:
        """
        Purpose: Select ranked candidates while preserving target topic coverage.
        Inputs: Instance state plus `candidates: pd.DataFrame`, `user_id: int`, `recent: list[str]`, `k: int`.
        Outputs: `pd.DataFrame` value produced by the workflow.
        """
        if k <= 0 or candidates.empty:
            return candidates.head(0)

        ranked = (
            candidates.sort_values("_score", ascending=False)
            .drop_duplicates("video_id")
            .copy()
        )
        ranked["_topic_key"] = ranked["topic"].astype(str)
        targets = self.topic_targets(user_id, recent, ranked, k)
        if not targets:
            return ranked.head(k)

        topic_frames = {
            topic: frame
            for topic, frame in ranked.groupby("_topic_key", sort=False)
            if targets.get(str(topic), 0) > 0
        }
        cursors = {topic: 0 for topic in topic_frames}
        selected_indices: list[Any] = []
        selected_video_ids: set[int] = set()
        selected_counts: Counter[str] = Counter()

        def peek(topic: str):
            """
            Purpose: Inspect the next unselected candidate for a topic without consuming it.
            Inputs: `topic: str`.
            Outputs: The computed value used by the caller.
            """
            frame = topic_frames.get(topic)
            if frame is None:
                return None
            cursor = cursors[topic]
            while cursor < len(frame):
                row = frame.iloc[cursor]
                video_id = int(row["video_id"])
                if video_id not in selected_video_ids:
                    cursors[topic] = cursor
                    return row
                cursor += 1
            cursors[topic] = cursor
            return None

        def pick(topic: str) -> bool:
            """
            Purpose: Consume the next candidate for a topic and record it as selected.
            Inputs: `topic: str`.
            Outputs: `bool` value produced by the workflow.
            """
            row = peek(topic)
            if row is None:
                return False
            cursors[topic] += 1
            selected_indices.append(row.name)
            selected_video_ids.add(int(row["video_id"]))
            selected_counts[topic] += 1
            return True

        for topic in self.front_row_topics(recent, targets):
            if len(selected_indices) >= min(TOP_ROW_SIZE, k):
                break
            if selected_counts[topic] < targets.get(topic, 0):
                pick(topic)

        while len(selected_indices) < k:
            active_topics = [
                topic
                for topic, target in targets.items()
                if selected_counts[topic] < target and peek(topic) is not None
            ]
            if not active_topics:
                break

            active_topics.sort(
                key=lambda topic: (
                    selected_counts[topic] / max(targets[topic], 1),
                    -targets[topic],
                    -float(peek(topic)["_score"]),
                )
            )
            pick(active_topics[0])

        if len(selected_indices) < k:
            for _, row in ranked.iterrows():
                if len(selected_indices) >= k:
                    break
                video_id = int(row["video_id"])
                if video_id in selected_video_ids:
                    continue
                selected_indices.append(row.name)
                selected_video_ids.add(video_id)

        return ranked.loc[selected_indices].head(k)

    def topic_targets(
        self,
        user_id: int,
        recent: list[str],
        candidates: pd.DataFrame,
        k: int,
    ) -> dict[str, int]:
        """
        Purpose: Compute per-topic recommendation counts for a request.
        Inputs: Instance state plus `user_id: int`, `recent: list[str]`, `candidates: pd.DataFrame`, `k: int`.
        Outputs: `dict[str, int]` value produced by the workflow.
        """
        if k <= 0 or candidates.empty:
            return {}

        available = candidates["_topic_key"].value_counts().astype(int).to_dict()
        profile = self.user_topic_preferences(user_id)
        recent_profile = recent_topic_distribution(recent)
        topic_weights = {
            topic: (
                (1.0 - PROFILE_RECENT_BLEND) * profile.get(topic, 0.0)
                + PROFILE_RECENT_BLEND * recent_profile.get(topic, 0.0)
            )
            for topic in available
        }
        if sum(topic_weights.values()) <= 0:
            topic_weights = {topic: 1.0 for topic in available}

        minimums = self.topic_minimums(user_id, recent, profile, available, k)
        targets = proportional_targets(topic_weights, available, k)
        for topic, minimum in minimums.items():
            targets[topic] = max(targets.get(topic, 0), min(minimum, available.get(topic, 0)))
        return rebalance_targets(targets, minimums, topic_weights, available, k)

    def topic_minimums(
        self,
        user_id: int,
        recent: list[str],
        profile: dict[str, float],
        available: dict[str, int],
        k: int,
    ) -> dict[str, int]:
        """
        Purpose: Compute minimum topic coverage requirements from user and recent-session signals.
        Inputs: Instance state plus `user_id: int`, `recent: list[str]`, `profile: dict[str, float]`, `available: dict[str, int]`, `k: int`.
        Outputs: `dict[str, int]` value produced by the workflow.
        """
        user = self.user_row(user_id)
        user_type = str(user.get("user_type", ""))
        minimums: dict[str, int] = {}

        for topic, weight in profile.items():
            if available.get(topic, 0) <= 0 or weight <= 0:
                continue
            minimum = 0
            if user_type == "specialist":
                if weight >= 0.08:
                    minimum = 2
                elif weight >= 0.03:
                    minimum = 1
            else:
                if weight >= 0.10:
                    minimum = max(3, round(k * 0.06))
                elif weight >= 0.05:
                    minimum = 2
                elif weight >= 0.015:
                    minimum = 1
            if minimum:
                minimums[topic] = min(minimum, available[topic])

        recent_unique = list(dict.fromkeys(reversed(recent[-6:])))
        for index, topic in enumerate(recent_unique):
            if available.get(topic, 0) <= 0:
                continue
            recent_minimum = LAST_TOPIC_MIN_ITEMS if index == 0 else RECENT_TOPIC_MIN_ITEMS
            minimums[topic] = min(
                max(minimums.get(topic, 0), recent_minimum),
                available[topic],
            )
        return minimums

    def front_row_topics(self, recent: list[str], targets: dict[str, int]) -> list[str]:
        """
        Purpose: Choose topics to prioritize in the first visible recommendation row.
        Inputs: Instance state plus `recent: list[str]`, `targets: dict[str, int]`.
        Outputs: `list[str]` value produced by the workflow.
        """
        if not targets:
            return []

        recent_unique = [topic for topic in dict.fromkeys(reversed(recent[-6:])) if topic in targets]
        front: list[str] = []
        if recent_unique:
            front.append(recent_unique[0])
            front.extend(recent_unique[1:TOP_ROW_SIZE])

        while len(front) < TOP_ROW_SIZE:
            choices = [
                topic for topic, target in targets.items() if front.count(topic) < target
            ]
            if not choices:
                break
            choices.sort(key=lambda topic: (-targets[topic], topic))
            front.append(choices[0])
        return front

    def catalog_topics(self) -> list[str]:
        """
        Purpose: List distinct topics available in the current video catalog.
        Inputs: Instance or class state only; no external call arguments.
        Outputs: `list[str]` value produced by the workflow.
        """
        if self.videos is None:
            return []
        return sorted(str(topic) for topic in self.videos["topic"].dropna().unique())

    def topic_by_video_id(self) -> dict[int, str]:
        """
        Purpose: Map video identifiers to catalog topic names.
        Inputs: Instance or class state only; no external call arguments.
        Outputs: `dict[int, str]` value produced by the workflow.
        """
        if self.videos is None:
            return {}
        rows = self.videos[["video_id", "topic"]].dropna()
        return dict(zip(rows["video_id"].astype(int), rows["topic"].astype(str), strict=True))

    def user_topic_preferences(self, user_id: int) -> dict[str, float]:
        """
        Purpose: Normalize one user profile into topic preference weights.
        Inputs: Instance state plus `user_id: int`.
        Outputs: `dict[str, float]` value produced by the workflow.
        """
        topics = self.catalog_topics()
        if not topics:
            return {}
        user = self.user_row(user_id)
        if not len(user):
            return {topic: 1.0 / len(topics) for topic in topics}
        prefs = {
            topic: max(float(user.get(f"pref_{topic}", 0.0) or 0.0), 0.0) for topic in topics
        }
        total = sum(prefs.values())
        return (
            {topic: value / total for topic, value in prefs.items()}
            if total > 0
            else {topic: 1.0 / len(topics) for topic in topics}
        )

    def recent_topics(self, session: list[int], limit: int = 10) -> list[str]:
        """
        Purpose: Translate a recent session into topic names.
        Inputs: Instance state plus `session: list[int]`, `limit: int`.
        Outputs: `list[str]` value produced by the workflow.
        """
        topics = self.topic_by_video_id()
        return [topics[vid] for vid in session[-limit:] if vid in topics]

    def seen_video_ids(self, user_id: int) -> set[int]:
        """
        Purpose: Collect video identifiers the user has already interacted with.
        Inputs: Instance state plus `user_id: int`.
        Outputs: `set[int]` value produced by the workflow.
        """
        if self.interactions is None:
            return set()
        return set(
            self.interactions.loc[self.interactions["user_id"] == user_id, "video_id"].astype(int)
        )

    def user_row(self, user_id: int):
        """
        Purpose: Return the stored user row when it exists.
        Inputs: Instance state plus `user_id: int`.
        Outputs: The computed value used by the caller.
        """
        return (
            self.users.iloc[user_id]
            if self.users is not None and 0 <= user_id < len(self.users)
            else {}
        )

    def _content_or_fallback(self, user_id: int, k: int) -> RecommendResponse:
        """
        Purpose: Choose content-based recommendations or catalog fallback recommendations.
        Inputs: Instance state plus `user_id: int`, `k: int`.
        Outputs: `RecommendResponse` value produced by the workflow.
        """
        if self.content_retriever is not None:
            session, watch_fractions = self.user_session(user_id, limit=50)
            video_ids, scores = self.content_retriever.recommend_from_session(
                session, watch_fractions=watch_fractions, k=k
            )
            if video_ids:
                return self._response(user_id, video_ids, scores)
        items = self.fallback_recommend(user_id, k)
        calibrate_scores(items)
        return RecommendResponse(user_id=user_id, items=items)

    def _content_scores(
        self,
        candidates: pd.DataFrame,
        session: list[int],
        watch_fractions: list[float],
        k: int,
        seen: set[int],
    ) -> dict[int, float]:
        """
        Purpose: Fetch content-retriever scores for a candidate pool.
        Inputs: Instance state plus `candidates: pd.DataFrame`, `session: list[int]`, `watch_fractions: list[float]`, `k: int`, `seen: set[int]`.
        Outputs: `dict[int, float]` value produced by the workflow.
        """
        if self.content_retriever is None:
            return {}
        pool_k = min(
            len(candidates) + len(seen),
            max(k * CONTENT_SCORE_POOL_MULTIPLIER, CONTENT_SCORE_POOL_MIN),
        )
        content_ids, scores = self.content_retriever.recommend_from_session(
            session, watch_fractions=watch_fractions, k=pool_k
        )
        return {vid: float(score) for vid, score in zip(content_ids, scores, strict=True)}

    def _response(
        self, user_id: int, video_ids, scores: list[float] | np.ndarray | torch.Tensor
    ) -> RecommendResponse:
        """
        Purpose: Assemble and score a RecommendResponse from video identifiers.
        Inputs: Instance state plus `user_id: int`, `video_ids`, `scores: list[float] | np.ndarray | torch.Tensor`.
        Outputs: `RecommendResponse` value produced by the workflow.
        """
        items = [self.video_item(int(vid)) for vid in video_ids]
        calibrate_scores(items, [float(s) for s in scores])
        return RecommendResponse(user_id=user_id, items=items)


def score_tensor(result) -> torch.Tensor:
    """
    Purpose: Normalize model prediction outputs into a single score tensor.
    Inputs: `result`.
    Outputs: `torch.Tensor` value produced by the workflow.
    """
    if isinstance(result, dict):
        if all(task in result for task in MTL_RANK_TASKS):
            return sum(
                torch.as_tensor(result[task], dtype=torch.float32).clamp(0.0, 1.0)
                for task in MTL_RANK_TASKS
            ) / len(MTL_RANK_TASKS)
        result = next(iter(result.values()))
    return torch.as_tensor(result, dtype=torch.float32)


def topk(scores: torch.Tensor, k: int) -> torch.return_types.topk:
    """
    Purpose: Return the highest available scores while clamping k to tensor size.
    Inputs: `scores: torch.Tensor`, `k: int`.
    Outputs: `torch.return_types.topk` value produced by the workflow.
    """
    scores = scores.float().reshape(-1)
    return scores.topk(min(max(int(k), 0), scores.numel()))


def numeric_column(df: pd.DataFrame, name: str, default: float = 0.0) -> pd.Series:
    """
    Purpose: Coerce a dataframe column into numeric values with defaults.
    Inputs: `df: pd.DataFrame`, `name: str`, `default: float`.
    Outputs: `pd.Series` value produced by the workflow.
    """
    return pd.to_numeric(
        df.get(name, pd.Series(default, index=df.index)), errors="coerce"
    ).fillna(default)


def quality_scores(df: pd.DataFrame) -> pd.Series:
    """
    Purpose: Compute catalog quality priors from engagement and freshness fields.
    Inputs: `df: pd.DataFrame`.
    Outputs: `pd.Series` value produced by the workflow.
    """
    raw_views = numeric_column(df, "view_count").clip(lower=0.0)
    raw_likes = numeric_column(df, "like_count").clip(lower=0.0)
    click = numeric_column(df, "click_score").clip(0.0, 1.0)
    watch = numeric_column(df, "watch_score").clip(0.0, 1.0)
    age = numeric_column(df, "upload_days_ago", 365.0).clip(lower=0.0)
    return (
        0.34 * watch
        + 0.28 * click
        + 0.18 * np.log1p(raw_views).rank(pct=True).astype(float)
        + 0.12 * np.log1p(raw_likes).rank(pct=True).astype(float)
        + 0.08 / (1.0 + age / 365.0)
    ).astype(float)


def recent_topic_distribution(recent: list[str]) -> dict[str, float]:
    """
    Purpose: Build a decayed topic distribution from recent session topics.
    Inputs: `recent: list[str]`.
    Outputs: `dict[str, float]` value produced by the workflow.
    """
    weights: dict[str, float] = {}
    for offset, topic in enumerate(reversed(recent[-8:])):
        weights[topic] = weights.get(topic, 0.0) + RECENT_TOPIC_DECAY**offset
    total = sum(weights.values())
    return {topic: value / total for topic, value in weights.items()} if total > 0 else {}


def proportional_targets(
    weights: dict[str, float],
    available: dict[str, int],
    k: int,
) -> dict[str, int]:
    """
    Purpose: Allocate recommendation counts proportionally to topic weights and availability.
    Inputs: `weights: dict[str, float]`, `available: dict[str, int]`, `k: int`.
    Outputs: `dict[str, int]` value produced by the workflow.
    """
    positive = {
        topic: max(weight, 0.0)
        for topic, weight in weights.items()
        if available.get(topic, 0) > 0
    }
    if not positive or k <= 0:
        return {}

    total = sum(positive.values()) or float(len(positive))
    raw_targets = {
        topic: (positive[topic] / total) * k if total > 0 else k / len(positive)
        for topic in positive
    }
    targets = {
        topic: min(int(raw), available[topic])
        for topic, raw in raw_targets.items()
    }

    while sum(targets.values()) < k:
        addable = [topic for topic in positive if targets[topic] < available[topic]]
        if not addable:
            break
        addable.sort(
            key=lambda topic: (
                raw_targets[topic] - int(raw_targets[topic]),
                positive[topic],
                available[topic] - targets[topic],
            ),
            reverse=True,
        )
        targets[addable[0]] += 1

    return targets


def rebalance_targets(
    targets: dict[str, int],
    minimums: dict[str, int],
    weights: dict[str, float],
    available: dict[str, int],
    k: int,
) -> dict[str, int]:
    """
    Purpose: Adjust topic targets so they satisfy minimums, availability, and requested k.
    Inputs: `targets: dict[str, int]`, `minimums: dict[str, int]`, `weights: dict[str, float]`, `available: dict[str, int]`, `k: int`.
    Outputs: `dict[str, int]` value produced by the workflow.
    """
    targets = {
        topic: min(max(count, 0), available.get(topic, 0))
        for topic, count in targets.items()
        if available.get(topic, 0) > 0
    }

    while sum(targets.values()) > k:
        removable = [
            topic for topic, count in targets.items() if count > minimums.get(topic, 0)
        ]
        if not removable:
            break
        removable.sort(key=lambda topic: (weights.get(topic, 0.0), -targets[topic], topic))
        targets[removable[0]] -= 1

    while sum(targets.values()) < k:
        addable = [topic for topic in available if targets.get(topic, 0) < available[topic]]
        if not addable:
            break
        addable.sort(
            key=lambda topic: (
                weights.get(topic, 0.0),
                available[topic] - targets.get(topic, 0),
                topic,
            ),
            reverse=True,
        )
        targets[addable[0]] = targets.get(addable[0], 0) + 1

    return {topic: count for topic, count in targets.items() if count > 0}


def calibrate_scores(items: list[VideoItem], rank_scores: list[float] | None = None) -> None:
    """
    Purpose: Map rank signals back onto display click, watch, and like scores.
    Inputs: `items: list[VideoItem]`, `rank_scores: list[float] | None`.
    Outputs: None; performs the described mutation, orchestration, or side effect.
    """
    if not items:
        return
    n = len(items)
    if rank_scores and max(rank_scores) - min(rank_scores) > 1e-9:
        low, high = min(rank_scores), max(rank_scores)
        score_norm = [(s - low) / (high - low) for s in rank_scores]
    else:
        score_norm = [1.0 - i / max(n - 1, 1) for i in range(n)]

    for rank, item in enumerate(items):
        rank_signal = (1.0 - rank / max(n - 1, 1)) ** 0.74
        relevance = 0.70 * rank_signal + 0.30 * score_norm[rank]
        item.click_score = max(0.0, min(1.0, 0.46 + 0.43 * relevance))
        item.watch_score = max(0.0, min(1.0, 0.38 + 0.42 * relevance))
        item.like_probability = max(0.0, min(1.0, 0.30 + 0.38 * relevance))
