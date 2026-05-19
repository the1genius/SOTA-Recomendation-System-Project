"""Content-based retriever using pre-computed Gemini text embeddings.

No training needed: given a watch session, build a taste vector as the
watch-weighted average of the session's video embeddings, then rank all
videos by cosine similarity.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from rs_project.model.base import Recommender


class ContentBasedRetriever(Recommender):
    """Cosine-similarity retriever over Gemini video embeddings.

    Parameters
    ----------
    embeddings_path:
        Path to `video_embeddings.npy` (shape [num_videos, embed_dim], float32).
    ids_path:
        Path to `video_embedding_ids.npy` (shape [num_videos,], int64).
        Maps row index → video_id.
    """

    def __init__(self, embeddings_path: Path, ids_path: Path) -> None:
        emb = np.load(embeddings_path).astype(np.float32)
        ids = np.load(ids_path).astype(np.int64)

        # L2-normalise so dot product == cosine similarity
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        self._emb = torch.tensor(emb / norms)          # (N, D)
        self._ids = ids                                  # video_id per row
        self._id_to_row: dict[int, int] = {int(vid): i for i, vid in enumerate(ids)}

    # ── Recommender interface ─────────────────────────────────────────────────

    def fit(self, train_data, *args, **kwargs) -> None:
        """No training needed — embeddings are pre-computed."""

    def predict(self, user_ids, item_ids=None, *args, **kwargs) -> torch.Tensor:
        """Not used directly — call `recommend_from_session` instead."""
        raise NotImplementedError("Use recommend_from_session for content-based retrieval.")

    def recommend_from_session(
        self,
        session_video_ids: list[int],
        watch_fractions: list[float] | None = None,
        k: int = 20,
        exclude_seen: bool = True,
    ) -> tuple[list[int], list[float]]:
        """Return (video_ids, scores) for the top-k most similar videos.

        Parameters
        ----------
        session_video_ids:
            Ordered list of video IDs the user watched in this session.
        watch_fractions:
            Per-video watch fraction (0–1). Used as weights when averaging
            embeddings. Defaults to uniform weights if None.
        k:
            Number of results to return.
        exclude_seen:
            If True, the session videos are removed from candidates.
        """
        if not session_video_ids:
            # Cold-start: return most-popular by index (proxy for view_count)
            return list(self._ids[:k].tolist()), [0.0] * k

        if watch_fractions is None:
            watch_fractions = [1.0] * len(session_video_ids)

        # Build taste vector — weighted average of available session embeddings
        vecs: list[np.ndarray] = []
        weights: list[float] = []
        for vid, wf in zip(session_video_ids, watch_fractions):
            row = self._id_to_row.get(int(vid))
            if row is not None:
                vecs.append(self._emb[row].numpy())
                weights.append(max(wf, 0.01))  # never zero-weight

        if not vecs:
            return list(self._ids[:k].tolist()), [0.0] * k

        w = np.array(weights, dtype=np.float32)
        w /= w.sum()
        taste = np.stack(vecs) * w[:, None]
        taste_vec = taste.sum(axis=0)
        norm = np.linalg.norm(taste_vec)
        if norm > 0:
            taste_vec /= norm

        # Cosine scores for all videos (emb is already L2-normalised)
        taste_t = torch.tensor(taste_vec)
        scores = (self._emb @ taste_t).numpy()  # (N,)

        if exclude_seen:
            seen_rows = {self._id_to_row[v] for v in session_video_ids if v in self._id_to_row}
            for r in seen_rows:
                scores[r] = -2.0

        top_rows = np.argpartition(scores, -k)[-k:]
        top_rows = top_rows[np.argsort(scores[top_rows])[::-1]]

        return (
            [int(self._ids[r]) for r in top_rows],
            [float(scores[r]) for r in top_rows],
        )
