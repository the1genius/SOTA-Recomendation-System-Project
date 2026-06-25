"""Two-tower recommender."""

import torch
import torch.nn.functional as F
from torch import nn

from .base import Recommender
from .training_utils import (
    EarlyStopper,
    default_device,
    embedding_ids,
    evaluating,
    mlp,
    reset_training_state,
    run_training,
    to_long,
)


class TwoTower(nn.Module, Recommender):

    """
    Purpose: Learn user and item towers for retrieval-style recommendation scoring.
    Inputs: Constructor arguments documented on `__init__`, or subclass implementations.
    Outputs: Instances of `TwoTower` for use in two-tower recommendation modeling.
    """
    def __init__(
        self,
        num_users,
        num_items,
        embedding_dim=64,
        hidden_dims=(128, 64),
        output_dim=64,
        dropout=0.0,
        normalize=True,
        text_emb_matrix=None,
    ):
        """
        Purpose: Initialize `TwoTower` with its configuration and cached state.
        Inputs: Instance state plus `num_users`, `num_items`, `embedding_dim`, `hidden_dims`, `output_dim`, `dropout`, `normalize`, `text_emb_matrix`.
        Outputs: None; initializes instance attributes or test fixture state.
        """
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.normalize = normalize

        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.user_tower = mlp(embedding_dim, hidden_dims, output_dim, dropout)
        self.item_tower = mlp(embedding_dim, hidden_dims, output_dim, dropout)

        if text_emb_matrix is not None:
            text_tensor = torch.as_tensor(text_emb_matrix, dtype=torch.float32)
            self.register_buffer("_text_emb", text_tensor)
            self.text_proj = nn.Linear(text_tensor.shape[1], output_dim, bias=False)
            self.text_weight = nn.Parameter(torch.tensor(1.0))
        else:
            self._text_emb = None
            self.text_proj = None
            self.text_weight = None
        reset_training_state(self)

    def encode_users(self, user_ids):
        """
        Purpose: Transform user ids into normalized user embeddings.
        Inputs: Instance state plus `user_ids`.
        Outputs: The computed value used by the caller.
        """
        ids = embedding_ids(user_ids, self.device)
        vectors = self.user_tower(self.user_embedding(ids))
        return F.normalize(vectors, dim=-1) if self.normalize else vectors

    def encode_items(self, item_ids):
        """
        Purpose: Transform item ids into normalized item embeddings.
        Inputs: Instance state plus `item_ids`.
        Outputs: The computed value used by the caller.
        """
        ids = embedding_ids(item_ids, self.device)
        vectors = self.item_tower(self.item_embedding(ids))
        if self.text_proj is not None:
            vectors = vectors + self.text_weight * self.text_proj(self._text_emb[ids])
        return F.normalize(vectors, dim=-1) if self.normalize else vectors

    def forward(self, user_ids, item_ids):
        """
        Purpose: Compute the neural-network forward pass for the provided tensors.
        Inputs: Instance state plus `user_ids`, `item_ids`.
        Outputs: The computed value used by the caller.
        """
        user_vectors = self.encode_users(user_ids)
        item_vectors = self.encode_items(item_ids)
        return (user_vectors * item_vectors).sum(dim=-1)

    def fit(
        self,
        train_data,
        epochs=10,
        lr=5e-3,
        weight_decay=1e-4,
        device=None,
        validation_data=None,
        early_stopping_patience=None,
        early_stopping_min_delta=0.0,
        restore_best_model=True,
        verbose=True,
    ):
        """
        Purpose: Train, adapt, or validate the model against the provided data interface.
        Inputs: Instance state plus `train_data`, `epochs`, `lr`, `weight_decay`, `device`, `validation_data`, `early_stopping_patience`, `early_stopping_min_delta`, `restore_best_model`, `verbose`.
        Outputs: The fitted model instance, or None for interface stubs that subclasses implement.
        """
        self.to(device or default_device())
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        reset_training_state(self)
        early_stopper = EarlyStopper(
            self,
            patience=early_stopping_patience,
            min_delta=early_stopping_min_delta,
            restore_best=restore_best_model,
        )

        return run_training(
            self,
            epochs,
            lambda: train_data,
            self._batch_loss,
            optimizer,
            early_stopper,
            (lambda: validation_data) if validation_data is not None else None,
            verbose,
        )

    def _batch_loss(self, batch):
        """
        Purpose: Compute training loss and row count for one batch.
        Inputs: Instance state plus `batch`.
        Outputs: The computed value used by the caller.
        """
        neg_ids = to_long(batch["neg_id"], self.device)
        mask = neg_ids >= 0
        if mask.any():
            users = to_long(batch["user_id"], self.device)[mask]
            pos_items = to_long(batch["item_id"], self.device)[mask]
            neg_items = neg_ids[mask]
            loss = F.softplus(self(users, neg_items) - self(users, pos_items)).mean()
            return loss, int(mask.sum().item())
        return None, 0

    @torch.no_grad()
    def predict(self, user_ids, item_ids=None, batch_size=None, device=None):
        """
        Purpose: Produce recommendation scores or task predictions from model inputs.
        Inputs: Instance state plus `user_ids`, `item_ids`, `batch_size`, `device`.
        Outputs: Prediction tensors, score matrices, or task-output dictionaries for the supplied inputs.
        """
        self.to(device or self.device)
        with evaluating(self):
            if item_ids is not None:
                return self(user_ids, item_ids).cpu()

            users = to_long(user_ids, self.device).reshape(-1)
            if not users.numel():
                return torch.empty((0, self.num_items), dtype=torch.float32)
            all_items = torch.arange(self.num_items, device=self.device)
            item_vectors = self.encode_items(all_items)
            scores = []
            step = batch_size or len(users)

            for start in range(0, len(users), step):
                user_vectors = self.encode_users(users[start : start + step])
                scores.append(user_vectors @ item_vectors.T)

            return torch.cat(scores).cpu()

    @property
    def device(self):
        """
        Purpose: Return the PyTorch device that owns the model parameters.
        Inputs: Instance or class state only; no external call arguments.
        Outputs: The computed value used by the caller.
        """
        return next(self.parameters()).device
