"""Transformer session encoder for next-item recommendation."""

import torch
from torch import nn

from .base import Recommender


class TransformerSessionEncoder(nn.Module, Recommender):
    """Encodes item sessions and scores the likely next item."""

    def __init__(
        self,
        num_items,
        embedding_dim=64,
        max_length=100,
        num_heads=4,
        num_layers=2,
        feedforward_dim=256,
        dropout=0.1,
        padding_idx=0,
    ):
        super().__init__()
        self.num_items = num_items
        self.max_length = max_length
        self.padding_idx = padding_idx

        self.item_embedding = nn.Embedding(num_items, embedding_dim, padding_idx=padding_idx)
        self.position_embedding = nn.Embedding(max_length, embedding_dim)

        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embedding_dim)
        self.output_bias = nn.Parameter(torch.zeros(num_items))

    def encode(self, sessions, mask=None):
        sessions = _sessions(sessions, self.device, self.max_length)
        mask = _mask(sessions, mask, self.padding_idx, self.device)

        positions = torch.arange(sessions.size(1), device=self.device).unsqueeze(0)
        x = self.item_embedding(sessions) + self.position_embedding(positions)

        encoded = self.encoder(x, src_key_padding_mask=~_safe_mask(mask))
        encoded = self.norm(encoded)
        return encoded[torch.arange(sessions.size(0), device=self.device), _last_index(mask)]

    def forward(self, sessions, mask=None):
        session_vectors = self.encode(sessions, mask)
        logits = session_vectors @ self.item_embedding.weight.T + self.output_bias

        if self.padding_idx is not None:
            logits[:, self.padding_idx] = torch.finfo(logits.dtype).min

        return logits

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
        ignore_index = self.padding_idx if self.padding_idx is not None else -100
        loss_fn = loss_fn or nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.history = []

        for epoch in range(epochs):
            self.train()
            total_loss = 0.0
            total_rows = 0

            for batch in train_data:
                sessions, targets, mask = _session_batch(batch, self.device)
                optimizer.zero_grad()
                loss = loss_fn(self(sessions, mask), targets)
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

        sessions, mask = _predict_input(user_ids)
        scores = []
        sessions = _sessions(sessions, self.device, self.max_length)
        mask = _mask(sessions, mask, self.padding_idx, self.device)

        for start in range(0, len(sessions), batch_size or len(sessions)):
            end = start + (batch_size or len(sessions))
            scores.append(self(sessions[start:end], mask[start:end]))

        scores = torch.cat(scores)
        if item_ids is None:
            return scores.cpu()

        item_ids = _long(item_ids, self.device)
        if item_ids.dim() == 1:
            return scores[:, item_ids].cpu()
        return scores.gather(1, item_ids).cpu()

    @property
    def device(self):
        return next(self.parameters()).device


def _session_batch(batch, device):
    if isinstance(batch, dict):
        sessions = _first(batch, "sessions", "session", "item_sequences", "sequence", "history", "x")
        targets = _first(batch, "targets", "target", "target_items", "target_item", "next_items", "next_item", "y")
        mask = batch.get("mask", batch.get("attention_mask"))
    else:
        sessions, targets = batch[:2]
        mask = batch[2] if len(batch) > 2 else None

    return _long(sessions, device), _long(targets, device).reshape(-1), None if mask is None else _bool(mask, device)


def _predict_input(value):
    if isinstance(value, dict):
        return _first(value, "sessions", "session", "item_sequences", "sequence", "history", "x"), value.get(
            "mask", value.get("attention_mask")
        )
    return value, None


def _sessions(value, device, max_length):
    value = _long(value, device)
    if value.dim() == 1:
        value = value.unsqueeze(0)
    return value[:, -max_length:]


def _mask(sessions, mask, padding_idx, device):
    if mask is None:
        return torch.ones_like(sessions, dtype=torch.bool) if padding_idx is None else sessions.ne(padding_idx)
    return _bool(mask, device)[:, -sessions.size(1) :]


def _safe_mask(mask):
    mask = mask.clone()
    mask[~mask.any(dim=1), 0] = True
    return mask


def _last_index(mask):
    positions = torch.arange(mask.size(1), device=mask.device)
    return (mask * positions).max(dim=1).values


def _first(batch, *keys):
    for key in keys:
        if key in batch:
            return batch[key]
    raise KeyError(f"Missing one of: {keys}")


def _long(value, device):
    return torch.as_tensor(value, dtype=torch.long, device=device)


def _bool(value, device):
    value = torch.as_tensor(value, dtype=torch.bool, device=device)
    return value.unsqueeze(0) if value.dim() == 1 else value


def _default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"
