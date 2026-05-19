"""Offline evaluation metrics for retrieval and ranking."""
from __future__ import annotations

import torch
from torch.utils.data import DataLoader


def hit_rate_at_k(scores: torch.Tensor, targets: torch.Tensor, k: int = 10) -> float:
    top_k = scores.topk(k, dim=-1).indices
    return (top_k == targets.unsqueeze(1)).any(dim=1).float().mean().item()


def ndcg_at_k(scores: torch.Tensor, targets: torch.Tensor, k: int = 10) -> float:
    top_k = scores.topk(k, dim=-1).indices
    hits = (top_k == targets.unsqueeze(1)).float()
    discounts = torch.log2(torch.arange(2, k + 2, dtype=torch.float32))
    return (hits / discounts).sum(dim=-1).mean().item()


def mean_reciprocal_rank(scores: torch.Tensor, targets: torch.Tensor) -> float:
    ranked = scores.argsort(dim=-1, descending=True)
    ranks = (ranked == targets.unsqueeze(1)).nonzero(as_tuple=False)[:, 1].float() + 1
    return (1.0 / ranks).mean().item()


def evaluate_model(model, loader: DataLoader, k: int = 10, device: str = "cpu") -> dict[str, float]:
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
