"""Consolidator: retrieve-then-rank pipeline or weighted ensemble."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .base import Recommender

_MTL_RANK_TASKS = ("ctr", "avd", "like_probability")


def _score_tensor(result) -> torch.Tensor:
    """
    Purpose: Convert individual model predictions to a tensor for ensemble averaging.
    Inputs: `result`.
    Outputs: `torch.Tensor` value produced by the workflow.
    """
    if isinstance(result, dict):
        if all(task in result for task in _MTL_RANK_TASKS):
            return sum(torch.as_tensor(result[task]).float() for task in _MTL_RANK_TASKS) / len(
                _MTL_RANK_TASKS
            )
        result = next(iter(result.values()))
    return torch.as_tensor(result).float()


class Ensemble(Recommender):

    """
    Purpose: Average predictions from multiple recommender models.
    Inputs: Constructor arguments documented on `__init__`, or subclass implementations.
    Outputs: Instances of `Ensemble` for use in ensemble recommendation scoring.
    """
    def __init__(self, models: Sequence[Recommender], weights: Sequence[float] | None = None):
        """
        Purpose: Initialize `Ensemble` with its configuration and cached state.
        Inputs: Instance state plus `models: Sequence[Recommender]`, `weights: Sequence[float] | None`.
        Outputs: None; initializes instance attributes or test fixture state.
        """
        self.models = list(models)
        n = len(self.models)
        if n == 0:
            raise ValueError("Ensemble requires at least one model.")
        self.weights = list(weights) if weights is not None else [1.0 / n] * n
        if len(self.weights) != n:
            raise ValueError("len(weights) must equal len(models)")

    def fit(self, train_data, *args, **kwargs):
        """
        Purpose: Train, adapt, or validate the model against the provided data interface.
        Inputs: Instance state plus `train_data`, `*args`, `**kwargs`.
        Outputs: The fitted model instance, or None for interface stubs that subclasses implement.
        """
        for m in self.models:
            m.fit(train_data, *args, **kwargs)
        return self

    def predict(self, user_ids, item_ids=None, *args, **kwargs):
        """
        Purpose: Produce recommendation scores or task predictions from model inputs.
        Inputs: Instance state plus `user_ids`, `item_ids`, `*args`, `**kwargs`.
        Outputs: Prediction tensors, score matrices, or task-output dictionaries for the supplied inputs.
        """
        combined: torch.Tensor | None = None
        for model, w in zip(self.models, self.weights, strict=True):
            scores = _score_tensor(model.predict(user_ids, item_ids, *args, **kwargs))
            lo = scores.min(dim=-1, keepdim=True).values
            hi = scores.max(dim=-1, keepdim=True).values
            scores = (scores - lo) / (hi - lo + 1e-8)
            combined = scores * w if combined is None else combined + scores * w
        return combined
