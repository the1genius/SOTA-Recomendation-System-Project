"""Transformer session encoder for next-item recommendation."""

import math
from functools import partial

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .base import Recommender
from .training_utils import (
    EarlyStopper,
    default_device,
    evaluating,
    reset_training_state,
    run_training,
    to_bool,
    to_long,
)


class TransformerSessionEncoder(nn.Module, Recommender):

    """
    Purpose: Encode watched-item sequences with a transformer for next-item scoring.
    Inputs: Constructor arguments documented on `__init__`, or subclass implementations.
    Outputs: Instances of `TransformerSessionEncoder` for use in session-aware transformer recommendation modeling.
    """
    def __init__(
        self,
        num_items,
        embedding_dim=64,
        max_length=None,
        num_heads=4,
        num_layers=2,
        feedforward_dim=256,
        dropout=0.1,
        padding_idx=None,
    ):
        """
        Purpose: Initialize `TransformerSessionEncoder` with its configuration and cached state.
        Inputs: Instance state plus `num_items`, `embedding_dim`, `max_length`, `num_heads`, `num_layers`, `feedforward_dim`, `dropout`, `padding_idx`.
        Outputs: None; initializes instance attributes or test fixture state.
        """
        super().__init__()
        if max_length is not None and max_length <= 0:
            raise ValueError("max_length must be positive when provided")
        self.num_items = num_items
        self.max_length = max_length
        if padding_idx is None:
            padding_idx = num_items
        self.padding_idx = padding_idx

        embedding_items = max(num_items, padding_idx + 1)
        self.item_embedding = nn.Embedding(embedding_items, embedding_dim, padding_idx=padding_idx)
        self.position_embedding = (
            nn.Embedding(max_length, embedding_dim) if max_length is not None else None
        )

        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(embedding_dim)
        self.output_bias = nn.Parameter(torch.zeros(num_items))

    def encode(self, sessions, mask=None):
        """
        Purpose: Encode item sessions into fixed-width hidden states.
        Inputs: Instance state plus `sessions`, `mask`.
        Outputs: The computed value used by the caller.
        """
        sessions = _sessions(sessions, self.device)
        mask = _mask(sessions, mask, self.padding_idx, self.device)
        sessions, mask = _trim_sessions(sessions, mask, self.max_length, self.padding_idx)
        last_indices = _last_index(mask)

        item_vectors = self.item_embedding(sessions)
        if self.position_embedding is None:
            positions = _sinusoidal_positions(
                sessions.size(1),
                item_vectors.size(-1),
                self.device,
                item_vectors.dtype,
            ).unsqueeze(0)
        else:
            position_ids = torch.arange(sessions.size(1), device=self.device).unsqueeze(0)
            positions = self.position_embedding(position_ids)
        x = item_vectors + positions

        encoded = self.encoder(
            x,
            mask=_causal_mask(sessions.size(1), self.device),
            src_key_padding_mask=~mask,
        )
        encoded = self.norm(encoded)
        return encoded[torch.arange(sessions.size(0), device=self.device), last_indices]

    def forward(self, sessions, mask=None):
        """
        Purpose: Compute the neural-network forward pass for the provided tensors.
        Inputs: Instance state plus `sessions`, `mask`.
        Outputs: The computed value used by the caller.
        """
        session_vectors = self.encode(sessions, mask)
        item_weights = self.item_embedding.weight[: self.num_items]
        return session_vectors @ item_weights.T + self.output_bias

    def fit(
        self,
        train_data,
        epochs=10,
        lr=5e-3,
        weight_decay=1e-4,
        loss_fn=None,
        device=None,
        validation_data=None,
        early_stopping_patience=None,
        early_stopping_min_delta=0.0,
        restore_best_model=True,
        verbose=True,
    ):
        """
        Purpose: Train, adapt, or validate the model against the provided data interface.
        Inputs: Instance state plus `train_data`, `epochs`, `lr`, `weight_decay`, `loss_fn`, `device`, `validation_data`, `early_stopping_patience`, `early_stopping_min_delta`, `restore_best_model`, `verbose`.
        Outputs: The fitted model instance, or None for interface stubs that subclasses implement.
        """
        self.to(device or default_device())
        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = loss_fn or nn.CrossEntropyLoss()
        reset_training_state(self)
        early_stopper = EarlyStopper(
            self,
            patience=early_stopping_patience,
            min_delta=early_stopping_min_delta,
            restore_best=restore_best_model,
        )

        batch_loss = partial(self._batch_loss, loss_fn=loss_fn)
        return run_training(
            self,
            epochs,
            lambda: train_data,
            batch_loss,
            optimizer,
            early_stopper,
            (lambda: validation_data) if validation_data is not None else None,
            verbose,
        )

    def _batch_loss(self, batch, loss_fn):
        """
        Purpose: Compute training loss and row count for one batch.
        Inputs: Instance state plus `batch`, `loss_fn`.
        Outputs: The computed value used by the caller.
        """
        sessions = to_long(batch["sessions"], self.device)
        targets = to_long(batch["targets"], self.device).reshape(-1)
        mask = to_bool(batch["mask"], self.device) if "mask" in batch else None
        return loss_fn(self(sessions, mask), targets), targets.shape[0]

    @torch.no_grad()
    def predict(self, user_ids, item_ids=None, batch_size=None, device=None):
        """
        Purpose: Produce recommendation scores or task predictions from model inputs.
        Inputs: Instance state plus `user_ids`, `item_ids`, `batch_size`, `device`.
        Outputs: Prediction tensors, score matrices, or task-output dictionaries for the supplied inputs.
        """
        self.to(device or self.device)
        with evaluating(self):
            if _is_empty_batch(user_ids):
                return _empty_scores(item_ids, self.num_items)

            sessions, mask = _predict_input(user_ids, self.padding_idx)
            scores = []
            sessions = _sessions(sessions, self.device)
            mask = _mask(sessions, mask, self.padding_idx, self.device)
            step = batch_size or len(sessions)

            for start in range(0, len(sessions), step):
                end = start + step
                scores.append(self(sessions[start:end], mask[start:end]))

            scores = torch.cat(scores)
            if item_ids is None:
                return scores.cpu()

            item_ids = to_long(item_ids, self.device)
            if item_ids.dim() == 1:
                return scores[:, item_ids].cpu()
            return scores.gather(1, item_ids).cpu()

    @property
    def device(self):
        """
        Purpose: Return the PyTorch device that owns the model parameters.
        Inputs: Instance or class state only; no external call arguments.
        Outputs: The computed value used by the caller.
        """
        return next(self.parameters()).device


def _predict_input(value, padding_idx=None):
    """
    Purpose: Normalize supported prediction input formats into session and mask tensors.
    Inputs: `value`, `padding_idx`.
    Outputs: The computed value used by the caller.
    """
    if isinstance(value, dict):
        sessions = value["sessions"]
        mask = value.get("mask")
        if mask is None:
            padded = _pad_ragged(sessions, padding_idx)
            if padded is not None:
                return padded
        return sessions, mask
    padded = _pad_ragged(value, padding_idx)
    if padded is not None:
        return padded
    return value, None


def _pad_ragged(value, padding_idx):
    """
    Purpose: Pad Python session lists into fixed-width tensors and masks.
    Inputs: `value`, `padding_idx`.
    Outputs: The computed value used by the caller.
    """
    if not isinstance(value, (list, tuple)) or not value:
        return None
    if not all(isinstance(seq, (list, tuple)) for seq in value):
        return None
    lengths = [len(seq) for seq in value]
    if len(set(lengths)) <= 1:
        return None
    pad = int(padding_idx or 0)
    tensors = [torch.as_tensor(seq, dtype=torch.long) for seq in value]
    sessions = pad_sequence(tensors, batch_first=True, padding_value=pad)
    lengths_t = torch.tensor(lengths)
    mask = torch.arange(sessions.size(1)).unsqueeze(0) < lengths_t.unsqueeze(1)
    return sessions, mask


def _sessions(value, device):
    """
    Purpose: Extract session tensors from a batch and move them to the model device.
    Inputs: `value`, `device`.
    Outputs: The computed value used by the caller.
    """
    value = to_long(value, device)
    if value.dim() == 1:
        value = value.unsqueeze(0)
    if value.size(1) == 0:
        raise ValueError("sessions must contain at least one item")
    return value


def _mask(sessions, mask, padding_idx, device):
    """
    Purpose: Extract or synthesize a boolean session mask for a batch.
    Inputs: `sessions`, `mask`, `padding_idx`, `device`.
    Outputs: The computed value used by the caller.
    """
    if mask is None:
        return (
            torch.ones_like(sessions, dtype=torch.bool)
            if padding_idx is None
            else sessions.ne(padding_idx)
        )
    return to_bool(mask, device)


def _trim_sessions(sessions, mask, max_length, padding_idx):
    """
    Purpose: Apply max-length trimming while preserving valid short sessions.
    Inputs: `sessions`, `mask`, `max_length`, `padding_idx`.
    Outputs: The computed value used by the caller.
    """
    if max_length is None:
        return sessions, mask
    if max_length <= 0:
        raise ValueError("max_length must be positive when provided")

    pad_value = int(padding_idx if padding_idx is not None else 0)
    trimmed = torch.full(
        (sessions.size(0), max_length), pad_value, dtype=sessions.dtype, device=sessions.device
    )
    trimmed_mask = torch.zeros(
        (sessions.size(0), max_length), dtype=torch.bool, device=sessions.device
    )

    valid_rank = mask.long().cumsum(dim=1) - 1
    valid_counts = mask.sum(dim=1, keepdim=True)
    keep = mask & (valid_rank >= valid_counts - max_length)
    destination = max_length - (valid_counts - valid_rank)
    rows = torch.arange(sessions.size(0), device=sessions.device).unsqueeze(1).expand_as(sessions)

    trimmed[rows[keep], destination[keep]] = sessions[keep]
    trimmed_mask[rows[keep], destination[keep]] = True

    return trimmed, trimmed_mask


def _last_index(mask):
    """
    Purpose: Find the final unpadded position in each session.
    Inputs: `mask`.
    Outputs: The computed value used by the caller.
    """
    if not mask.any(dim=1).all():
        raise ValueError("sessions must contain at least one unmasked item")
    positions = torch.arange(mask.size(1), device=mask.device)
    return (mask * positions).max(dim=1).values


def _causal_mask(length, device):
    """
    Purpose: Create an autoregressive attention mask for session encoding.
    Inputs: `length`, `device`.
    Outputs: The computed value used by the caller.
    """
    return torch.triu(torch.ones((length, length), dtype=torch.bool, device=device), diagonal=1)


def _is_empty_batch(value):
    """
    Purpose: Detect prediction inputs with zero rows.
    Inputs: `value`.
    Outputs: The computed value used by the caller.
    """
    if isinstance(value, dict):
        value = value["sessions"]
    if isinstance(value, torch.Tensor):
        return value.dim() > 0 and value.size(0) == 0
    return isinstance(value, (list, tuple)) and len(value) == 0


def _empty_scores(item_ids, num_items):
    """
    Purpose: Create an empty score matrix with the right item dimension.
    Inputs: `item_ids`, `num_items`.
    Outputs: The computed value used by the caller.
    """
    if item_ids is None:
        width = num_items
    else:
        item_ids = torch.as_tensor(item_ids)
        width = item_ids.numel() if item_ids.dim() <= 1 else item_ids.size(-1)
    return torch.empty((0, width), dtype=torch.float32)


def _sinusoidal_positions(length, dim, device, dtype):
    """
    Purpose: Generate sinusoidal position encodings for transformer inputs.
    Inputs: `length`, `dim`, `device`, `dtype`.
    Outputs: The computed value used by the caller.
    """
    positions = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim)
    )
    enc = torch.zeros(length, dim, device=device, dtype=torch.float32)
    enc[:, 0::2] = torch.sin(positions * div_term)
    enc[:, 1::2] = torch.cos(positions * div_term[: enc[:, 1::2].shape[1]])
    return enc.to(dtype=dtype)
