"""Offline evaluation metrics for retrieval and ranking."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader


def hit_rate_at_k(scores: torch.Tensor, targets: torch.Tensor, k: int = 10) -> float:
    """
    Purpose: Implement `hit rate at k` behavior for ranking metric evaluation.
    Inputs: `scores: torch.Tensor`, `targets: torch.Tensor`, `k: int`.
    Outputs: `float` value produced by the workflow.
    """
    k = _safe_k(scores, k)
    top_k = scores.topk(k, dim=-1).indices
    return (top_k == targets.unsqueeze(1)).any(dim=1).float().mean().item()


def ndcg_at_k(scores: torch.Tensor, targets: torch.Tensor, k: int = 10) -> float:
    """
    Purpose: Implement `ndcg at k` behavior for ranking metric evaluation.
    Inputs: `scores: torch.Tensor`, `targets: torch.Tensor`, `k: int`.
    Outputs: `float` value produced by the workflow.
    """
    k = _safe_k(scores, k)
    top_k = scores.topk(k, dim=-1).indices
    hits = (top_k == targets.unsqueeze(1)).float()
    discounts = torch.log2(torch.arange(2, k + 2, dtype=torch.float32))
    return (hits / discounts).sum(dim=-1).mean().item()


def mean_reciprocal_rank(scores: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Purpose: Implement `mean reciprocal rank` behavior for ranking metric evaluation.
    Inputs: `scores: torch.Tensor`, `targets: torch.Tensor`.
    Outputs: `float` value produced by the workflow.
    """
    ranked = scores.argsort(dim=-1, descending=True)
    ranks = (ranked == targets.unsqueeze(1)).nonzero(as_tuple=False)[:, 1].float() + 1
    if ranks.numel() == 0:
        return 0.0
    return (1.0 / ranks).mean().item()


def _safe_k(scores: torch.Tensor, k: int) -> int:
    """
    Purpose: Implement `safe k` behavior for ranking metric evaluation.
    Inputs: `scores: torch.Tensor`, `k: int`.
    Outputs: `int` value produced by the workflow.
    """
    if scores.ndim == 0 or scores.size(-1) == 0:
        raise ValueError("scores must include at least one candidate item.")
    return min(max(int(k), 1), scores.size(-1))


def evaluate_model(model, loader: DataLoader, k: int = 10, device: str = "cpu") -> dict[str, float]:
    """
    Purpose: Implement `evaluate model` behavior for ranking metric evaluation.
    Inputs: `model`, `loader: DataLoader`, `k: int`, `device: str`.
    Outputs: `dict[str, float]` value produced by the workflow.
    """
    model.eval()
    all_scores, all_targets = [], []

    with torch.no_grad():
        for batch in loader:
            user_ids = batch["user_id"].to(device)
            targets = batch["item_id"]
            scores = model.predict(user_ids)
            all_scores.append(scores.cpu())
            all_targets.append(targets.cpu())

    scores = torch.cat(all_scores)
    targets = torch.cat(all_targets)

    return {
        f"hit_rate@{k}": hit_rate_at_k(scores, targets, k),
        f"ndcg@{k}": ndcg_at_k(scores, targets, k),
        "mrr": mean_reciprocal_rank(scores, targets),
    }
