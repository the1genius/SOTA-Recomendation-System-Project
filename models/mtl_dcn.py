"""Multi-task Deep & Cross Network recommender."""

import torch
from torch import nn

from .base import Recommender


class MTLDCNRecommender(nn.Module, Recommender):
    """Multi-task Deep & Cross Network recommender."""
    def __init__(
        self,
        categorical_cardinalities,
        dense_dim=0,
        embedding_dim=16,
        task_names=("ctr", "rating"),
        cross_layers=2,
        deep_dims=(128, 64),
        head_dims=(64,),
        dropout=0.1,
    ):
        super().__init__()
        self.categorical_cardinalities = dict(categorical_cardinalities)
        self.dense_dim = dense_dim
        self.task_names = tuple(task_names)

        self.embeddings = nn.ModuleDict(
            {
                name: nn.Embedding(cardinality, embedding_dim)
                for name, cardinality in self.categorical_cardinalities.items()
            }
        )

        input_dim = len(self.embeddings) * embedding_dim + dense_dim
        self.cross = CrossNetwork(input_dim, cross_layers)
        self.deep = _mlp(input_dim, deep_dims, deep_dims[-1], dropout) if deep_dims else nn.Identity()

        shared_dim = input_dim + (deep_dims[-1] if deep_dims else input_dim)
        self.heads = nn.ModuleDict(
            {task: _mlp(shared_dim, head_dims, 1, dropout) for task in self.task_names}
        )

    def forward(self, features):
        x = self._features(features)
        shared = torch.cat([self.cross(x), self.deep(x)], dim=-1)
        return {task: head(shared).squeeze(-1) for task, head in self.heads.items()}

    def fit(
        self,
        train_data,
        epochs=1000,
        lr=1e-3,
        weight_decay=0.0,
        loss_fns=None,
        task_weights=None,
        device=None,
        verbose=True,
    ):
        self.to(device or _default_device())
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fns = loss_fns or {}
        task_weights = task_weights or {}
        default_loss = nn.MSELoss()
        self.history = []

        for epoch in range(epochs):
            self.train()
            total_loss = 0.0
            batches = 0

            for batch in train_data:
                outputs = self(batch)
                loss = 0

                for task, predictions in outputs.items():
                    target = _target(batch, task, self.device)
                    if target is None:
                        continue
                    task_loss = loss_fns.get(task, default_loss)(predictions, target)
                    loss = loss + task_weights.get(task, 1.0) * task_loss

                if not torch.is_tensor(loss):
                    raise KeyError(f"No targets found for tasks: {self.task_names}")

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                batches += 1

            mean_loss = total_loss / max(batches, 1)
            self.history.append(mean_loss)
            if verbose:
                print(f"epoch={epoch + 1} loss={mean_loss:.6f}")

        return self

    @torch.no_grad()
    def predict(self, user_ids, item_ids=None, features=None, device=None):
        self.to(device or self.device)
        self.eval()

        if isinstance(user_ids, dict) and item_ids is None:
            batch = user_ids
        else:
            batch = dict(features or {})
            batch["user_id"] = user_ids
            batch["item_id"] = item_ids

        return {task: values.cpu() for task, values in self(batch).items()}

    def _features(self, batch):
        pieces = []

        for name, embedding in self.embeddings.items():
            if name not in batch:
                raise KeyError(f"Missing categorical feature: {name}")
            pieces.append(embedding(_long(batch[name], self.device).reshape(-1)))

        if self.dense_dim:
            dense = batch.get("dense", batch.get("dense_features"))
            if dense is None:
                raise KeyError("Missing dense features.")
            pieces.append(_float(dense, self.device).reshape(-1, self.dense_dim))

        return torch.cat(pieces, dim=-1)

    @property
    def device(self):
        return next(self.parameters()).device


class CrossNetwork(nn.Module):
    def __init__(self, input_dim, layers):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(input_dim, 1) for _ in range(layers))
        self.biases = nn.ParameterList(nn.Parameter(torch.zeros(input_dim)) for _ in range(layers))

    def forward(self, x0):
        x = x0
        for layer, bias in zip(self.layers, self.biases):
            x = x0 * layer(x) + bias + x
        return x


MTLDCN = MTLDCNRecommender


def _mlp(input_dim, hidden_dims, output_dim, dropout):
    layers = []
    dims = [input_dim, *hidden_dims]

    for in_dim, out_dim in zip(dims, hidden_dims):
        layers += [nn.Linear(in_dim, out_dim), nn.ReLU()]
        if dropout:
            layers.append(nn.Dropout(dropout))

    layers.append(nn.Linear(dims[-1], output_dim))
    return nn.Sequential(*layers)


def _target(batch, task, device):
    targets = batch.get("targets")
    if isinstance(targets, dict) and task in targets:
        return _float(targets[task], device)
    if task in batch:
        return _float(batch[task], device)
    if f"{task}_target" in batch:
        return _float(batch[f"{task}_target"], device)
    return None


def _long(value, device):
    return torch.as_tensor(value, dtype=torch.long, device=device)


def _float(value, device):
    return torch.as_tensor(value, dtype=torch.float32, device=device).reshape(-1)


def _default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"
