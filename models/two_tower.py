"""Two-tower recommender."""

import torch
import torch.nn.functional as F
from torch import nn

from .base import Recommender


class TwoTower(nn.Module, Recommender):
    """Learns separate user and item towers and scores pairs by dot product."""

    def __init__(
        self,
        num_users,
        num_items,
        embedding_dim=64,
        hidden_dims=(128, 64),
        output_dim=64,
        dropout=0.0,
        normalize=True,
    ):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.normalize = normalize

        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.user_tower = _mlp(embedding_dim, hidden_dims, output_dim, dropout)
        self.item_tower = _mlp(embedding_dim, hidden_dims, output_dim, dropout)

    def encode_users(self, user_ids):
        vectors = self.user_tower(self.user_embedding(_long(user_ids, self.device)))
        return F.normalize(vectors, dim=-1) if self.normalize else vectors

    def encode_items(self, item_ids):
        vectors = self.item_tower(self.item_embedding(_long(item_ids, self.device)))
        return F.normalize(vectors, dim=-1) if self.normalize else vectors

    def forward(self, user_ids, item_ids):
        user_vectors = self.encode_users(user_ids)
        item_vectors = self.encode_items(item_ids)
        return (user_vectors * item_vectors).sum(dim=-1)

    def fit(
        self,
        train_data,
        epochs=1000,
        lr=1e-3,
        weight_decay=0.0,
        loss_fn=None,
        device=None,
        verbose=True,
    ):
        self.to(device or _default_device())
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = loss_fn or nn.MSELoss()
        self.history = []

        for epoch in range(epochs):
            self.train()
            total_loss = 0.0
            total_rows = 0

            for batch in train_data:
                users, items, targets = _interaction_batch(batch, self.device)
                optimizer.zero_grad()
                loss = loss_fn(self(users, items), targets)
                loss.backward()
                optimizer.step()

                rows = targets.numel()
                total_loss += loss.item() * rows
                total_rows += rows

            mean_loss = total_loss / max(total_rows, 1)
            self.history.append(mean_loss)
            if verbose:
                print(f"epoch={epoch + 1} loss={mean_loss:.6f}")

        return self

    @torch.no_grad()
    def predict(self, user_ids, item_ids=None, batch_size=None, device=None):
        self.to(device or self.device)
        self.eval()

        if item_ids is not None:
            return self(user_ids, item_ids).cpu()

        users = _long(user_ids, self.device).reshape(-1)
        all_items = torch.arange(self.num_items, device=self.device)
        item_vectors = self.encode_items(all_items)
        scores = []

        for start in range(0, len(users), batch_size or len(users)):
            user_vectors = self.encode_users(users[start : start + (batch_size or len(users))])
            scores.append(user_vectors @ item_vectors.T)

        return torch.cat(scores).cpu()

    @property
    def device(self):
        return next(self.parameters()).device


def _mlp(input_dim, hidden_dims, output_dim, dropout):
    layers = []
    dims = [input_dim, *hidden_dims]

    for in_dim, out_dim in zip(dims, hidden_dims):
        layers += [nn.Linear(in_dim, out_dim), nn.ReLU()]
        if dropout:
            layers.append(nn.Dropout(dropout))

    layers.append(nn.Linear(dims[-1], output_dim))
    return nn.Sequential(*layers)


def _interaction_batch(batch, device):
    if isinstance(batch, dict):
        users = batch.get("user_id", batch.get("user_ids"))
        items = batch.get("item_id", batch.get("item_ids"))
        targets = batch.get("target", batch.get("targets", batch.get("rating", batch.get("label"))))
    else:
        users, items, targets = batch[:3]

    return _long(users, device), _long(items, device), _float(targets, device)


def _long(value, device):
    return torch.as_tensor(value, dtype=torch.long, device=device)


def _float(value, device):
    return torch.as_tensor(value, dtype=torch.float32, device=device).reshape(-1)


def _default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"
