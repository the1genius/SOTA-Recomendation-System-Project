"""Consolidator: retrieve-then-rank pipeline or weighted ensemble."""
from __future__ import annotations

from typing import Sequence

import torch

from .base import Recommender


class RetrieveAndRank(Recommender):
    """Two-stage pipeline: retriever produces candidates, ranker scores them."""

    def __init__(self, retriever: Recommender, ranker: Recommender, retrieval_k: int = 200):
        self.retriever = retriever
        self.ranker = ranker
        self.retrieval_k = retrieval_k

    def fit(self, train_data, *args, **kwargs):
        self.retriever.fit(train_data, *args, **kwargs)
        self.ranker.fit(train_data, *args, **kwargs)
        return self

    def predict(self, user_ids, item_ids=None, *args, **kwargs):
        retrieval_scores = self.retriever.predict(user_ids)          # (B, num_items)
        candidates = retrieval_scores.topk(self.retrieval_k, dim=-1).indices  # (B, k)

        all_scores = []
        for i, uid in enumerate(torch.as_tensor(user_ids).reshape(-1).tolist()):
            cands = candidates[i]
            uids = torch.full_like(cands, uid)
            rerank_scores = self.ranker.predict(uids, cands)

            full = torch.full((retrieval_scores.size(-1),), float("-inf"))
            full[cands] = rerank_scores.float().reshape(-1)
            all_scores.append(full)

        return torch.stack(all_scores)


class Ensemble(Recommender):
    """Weighted linear combination of multiple recommenders (scores are min-max normalised)."""

    def __init__(self, models: Sequence[Recommender], weights: Sequence[float] | None = None):
        self.models = list(models)
        n = len(self.models)
        self.weights = list(weights) if weights is not None else [1.0 / n] * n
        if len(self.weights) != n:
            raise ValueError("len(weights) must equal len(models)")

    def fit(self, train_data, *args, **kwargs):
        for m in self.models:
            m.fit(train_data, *args, **kwargs)
        return self

    def predict(self, user_ids, item_ids=None, *args, **kwargs):
        combined: torch.Tensor | None = None
        for model, w in zip(self.models, self.weights):
            scores = model.predict(user_ids, item_ids, *args, **kwargs).float()
            lo = scores.min(dim=-1, keepdim=True).values
            hi = scores.max(dim=-1, keepdim=True).values
            scores = (scores - lo) / (hi - lo + 1e-8)
            combined = scores * w if combined is None else combined + scores * w
        return combined
