"""Session-aware content retriever over precomputed video embeddings."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from rs_project.model.base import Recommender


def _normalise(values: np.ndarray) -> np.ndarray:
    """
    Purpose: L2-normalize embedding rows while avoiding division by zero.
    Inputs: `values: np.ndarray`.
    Outputs: `np.ndarray` value produced by the workflow.
    """
    values = values.astype(np.float32)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros_like(values, dtype=np.float32)
    safe = values.copy()
    low = float(safe[finite].min())
    high = float(safe[finite].max())
    safe[~finite] = low
    if high - low <= 1e-8:
        return np.zeros_like(safe, dtype=np.float32)
    return ((safe - low) / (high - low)).astype(np.float32)


def _num(df: pd.DataFrame, name: str, default: float = 0.0) -> np.ndarray:
    """
    Purpose: Read and coerce one numeric metadata field with a fallback value.
    Inputs: `df: pd.DataFrame`, `name: str`, `default: float`.
    Outputs: `np.ndarray` value produced by the workflow.
    """
    if name not in df.columns:
        return np.full(len(df), default, dtype=np.float32)
    return pd.to_numeric(df[name], errors="coerce").fillna(default).to_numpy(dtype=np.float32)


class ContentBasedRetriever(Recommender):
    """
    Purpose: Rank videos by semantic similarity to recent session content.
    Inputs: Constructor arguments documented on `__init__`, or subclass implementations.
    Outputs: Instances of `ContentBasedRetriever` for use in content-based retrieval.
    """
    def __init__(
        self, embeddings_path: Path, ids_path: Path, videos_path: Path | None = None
    ) -> None:
        """
        Purpose: Initialize `ContentBasedRetriever` with its configuration and cached state.
        Inputs: Instance state plus `embeddings_path: Path`, `ids_path: Path`, `videos_path: Path | None`.
        Outputs: None; initializes instance attributes or test fixture state.
        """
        emb = np.load(embeddings_path).astype(np.float32)
        ids = np.load(ids_path).astype(np.int64)
        if len(emb) == 0:
            raise ValueError("Content embeddings are empty.")
        if len(emb) != len(ids):
            raise ValueError(
                f"Content embeddings and ids are out of sync: {len(emb)} embeddings for {len(ids)} ids."
            )

        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        self._emb_np = (emb / norms).astype(np.float32)
        self._ids = ids
        self._id_to_row: dict[int, int] = {int(vid): i for i, vid in enumerate(ids)}

        self._meta = self._load_metadata(videos_path)
        self._topics = self._meta["topic"].fillna("").astype(str).to_numpy()
        self._playlists = self._meta["playlist_name"].fillna("").astype(str).to_numpy()
        self._channels = self._meta["channel_name"].fillna("").astype(str).to_numpy()
        self._quality = self._build_quality_prior(self._meta)

    # Recommender interface

    def fit(self, train_data, *args, **kwargs) -> None:
        """
        Purpose: Train, adapt, or validate the model against the provided data interface.
        Inputs: Instance state plus `train_data`, `*args`, `**kwargs`.
        Outputs: The fitted model instance, or None for interface stubs that subclasses implement.
        """
        pass

    def predict(self, user_ids, item_ids=None, *args, **kwargs):
        """
        Purpose: Produce recommendation scores or task predictions from model inputs.
        Inputs: Instance state plus `user_ids`, `item_ids`, `*args`, `**kwargs`.
        Outputs: Prediction tensors, score matrices, or task-output dictionaries for the supplied inputs.
        """
        raise NotImplementedError("Use recommend_from_session for content-based retrieval.")

    def _load_metadata(self, videos_path: Path | None) -> pd.DataFrame:
        """
        Purpose: Load video metadata and align it to embedding ids.
        Inputs: Instance state plus `videos_path: Path | None`.
        Outputs: `pd.DataFrame` value produced by the workflow.
        """
        base = pd.DataFrame({"video_id": self._ids})
        if videos_path is None or not videos_path.exists():
            meta = base
        else:
            videos = pd.read_csv(videos_path)
            videos = videos.drop_duplicates("video_id", keep="first")
            meta = base.merge(videos, on="video_id", how="left", sort=False)

        for column in ("topic", "playlist_name", "channel_name"):
            if column not in meta.columns:
                meta[column] = ""
        return meta

    def _build_quality_prior(self, meta: pd.DataFrame) -> np.ndarray:
        """
        Purpose: Compute normalized quality priors for content retrieval tie-breaking.
        Inputs: Instance state plus `meta: pd.DataFrame`.
        Outputs: `np.ndarray` value produced by the workflow.
        """
        views = _normalise(np.log1p(np.maximum(_num(meta, "view_count"), 0.0)))
        likes = _normalise(np.log1p(np.maximum(_num(meta, "like_count"), 0.0)))
        click = np.clip(_num(meta, "click_score"), 0.0, 1.0)
        watch = np.clip(_num(meta, "watch_score"), 0.0, 1.0)
        upload_age = np.maximum(_num(meta, "upload_days_ago", 365.0), 0.0)
        freshness = 1.0 / (1.0 + upload_age / 365.0)
        quality = 0.34 * watch + 0.28 * click + 0.18 * views + 0.12 * likes + 0.08 * freshness
        return _normalise(quality)

    def _popular_rows(self, k: int, excluded_rows: set[int] | None = None) -> list[int]:
        """
        Purpose: Select popular metadata rows for fallback content recommendations.
        Inputs: Instance state plus `k: int`, `excluded_rows: set[int] | None`.
        Outputs: `list[int]` value produced by the workflow.
        """
        scores = self._quality.copy()
        if not np.isfinite(scores).any() or float(scores.max()) <= 1e-8:
            scores = np.linspace(1.0, 0.0, len(self._ids), dtype=np.float32)
        return self._select_rows(scores, k, excluded_rows or set())

    def _result(self, rows: list[int], scores: np.ndarray | None = None) -> tuple[list[int], list[float]]:
        """
        Purpose: Return video ids and scores from selected metadata rows.
        Inputs: Instance state plus `rows: list[int]`, `scores: np.ndarray | None`.
        Outputs: `tuple[list[int], list[float]]` value produced by the workflow.
        """
        values = self._quality if scores is None else scores
        return [int(self._ids[row]) for row in rows], [float(values[row]) for row in rows]

    def _weighted_affinity(
        self,
        values: np.ndarray,
        session_rows: list[int],
        weights: np.ndarray,
    ) -> np.ndarray:
        """
        Purpose: Build a weighted session embedding from watched items and watch fractions.
        Inputs: Instance state plus `values: np.ndarray`, `session_rows: list[int]`, `weights: np.ndarray`.
        Outputs: `np.ndarray` value produced by the workflow.
        """
        totals: defaultdict[str, float] = defaultdict(float)
        for row, weight in zip(session_rows, weights, strict=True):
            value = values[row]
            if value:
                totals[str(value)] += float(weight)

        total = sum(totals.values())
        if total <= 0:
            return np.zeros(len(self._ids), dtype=np.float32)
        return np.array([totals.get(str(value), 0.0) / total for value in values], dtype=np.float32)

    def _select_rows(self, scores: np.ndarray, k: int, excluded_rows: set[int]) -> list[int]:
        """
        Purpose: Filter and rank content candidates while excluding seen videos.
        Inputs: Instance state plus `scores: np.ndarray`, `k: int`, `excluded_rows: set[int]`.
        Outputs: `list[int]` value produced by the workflow.
        """
        safe_scores = scores.astype(np.float32).copy()
        for row in excluded_rows:
            safe_scores[row] = -np.inf

        finite_rows = np.flatnonzero(np.isfinite(safe_scores))
        pool_size = min(len(finite_rows), max(k * 8, 80))
        ordered = finite_rows[np.argsort(safe_scores[finite_rows])[::-1]][:pool_size].tolist()
        selected: list[int] = []
        topic_counts: defaultdict[str, int] = defaultdict(int)
        playlist_counts: defaultdict[str, int] = defaultdict(int)

        while ordered and len(selected) < k:
            best_ix = 0
            best_score = -np.inf
            selected_emb = self._emb_np[selected] if selected else None
            for ix, row in enumerate(ordered):
                adjusted = float(safe_scores[row])
                if selected_emb is not None:
                    max_similarity = float(np.max(selected_emb @ self._emb_np[row]))
                    adjusted -= 0.10 * max(max_similarity, 0.0)
                topic = self._topics[row]
                playlist = self._playlists[row]
                if topic:
                    adjusted -= 0.025 * topic_counts[str(topic)]
                if playlist:
                    adjusted -= 0.035 * playlist_counts[str(playlist)]
                if adjusted > best_score:
                    best_score = adjusted
                    best_ix = ix

            row = ordered.pop(best_ix)
            selected.append(row)
            if self._topics[row]:
                topic_counts[str(self._topics[row])] += 1
            if self._playlists[row]:
                playlist_counts[str(self._playlists[row])] += 1

        return selected

    def recommend_from_session(
        self,
        session_video_ids: list[int],
        watch_fractions: list[float] | None = None,
        k: int = 20,
        exclude_seen: bool = True,
    ) -> tuple[list[int], list[float]]:
        """
        Purpose: Recommend videos similar to a weighted session profile.
        Inputs: Instance state plus `session_video_ids: list[int]`, `watch_fractions: list[float] | None`, `k: int`, `exclude_seen: bool`.
        Outputs: `tuple[list[int], list[float]]` value produced by the workflow.
        """
        k = min(max(int(k), 0), len(self._ids))
        if k == 0:
            return [], []

        if not session_video_ids:
            return self._result(self._popular_rows(k))

        if watch_fractions is None:
            watch_fractions = [1.0] * len(session_video_ids)

        vecs: list[np.ndarray] = []
        weights: list[float] = []
        session_rows: list[int] = []
        n_events = max(len(session_video_ids), 1)
        for pos, (vid, wf) in enumerate(zip(session_video_ids, watch_fractions, strict=False)):
            row = self._id_to_row.get(int(vid))
            if row is not None:
                recency_boost = 0.80 + 0.45 * ((pos + 1) / n_events)
                vecs.append(self._emb_np[row])
                weights.append(max(float(wf), 0.05) * recency_boost)
                session_rows.append(row)

        if not vecs:
            return self._result(self._popular_rows(k))

        w = np.array(weights, dtype=np.float32)
        w /= w.sum()
        taste_vec = (np.stack(vecs) * w[:, None]).sum(axis=0)
        norm = np.linalg.norm(taste_vec)
        if norm > 0:
            taste_vec /= norm

        semantic = np.clip((self._emb_np @ taste_vec + 1.0) / 2.0, 0.0, 1.0)
        topic_affinity = self._weighted_affinity(self._topics, session_rows, w)
        playlist_affinity = self._weighted_affinity(self._playlists, session_rows, w)
        channel_affinity = self._weighted_affinity(self._channels, session_rows, w)
        scores = (
            0.58 * semantic
            + 0.14 * topic_affinity
            + 0.09 * playlist_affinity
            + 0.06 * channel_affinity
            + 0.13 * self._quality
        ).astype(np.float32)

        seen_rows: set[int] = set()
        if exclude_seen:
            seen_rows = {self._id_to_row[v] for v in session_video_ids if v in self._id_to_row}

        return self._result(self._select_rows(scores, k, seen_rows), np.clip(scores, 0.0, 1.0))
