from __future__ import annotations

import numpy as np
import torch
from torch import nn


class UserTransformerTower(nn.Module):
    def __init__(
        self,
        num_items: int,
        embedding_dim: int,
        max_seq_len: int,
        item_initializers: np.ndarray,
        num_layers: int = 2,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.item_embedding = nn.Embedding(num_items + 1, embedding_dim, padding_idx=0)
        self.position_embedding = nn.Embedding(max_seq_len, embedding_dim)
        heads = 4 if embedding_dim % 4 == 0 else 2
        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=heads,
            dim_feedforward=embedding_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(embedding_dim)
        self.projection = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.LayerNorm(embedding_dim),
        )
        self.cold_user = nn.Parameter(torch.zeros(embedding_dim))
        with torch.no_grad():
            init = torch.as_tensor(item_initializers, dtype=torch.float32)
            self.item_embedding.weight[1 : len(item_initializers) + 1].copy_(init)

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        padding_mask = sequences.eq(0)
        empty_rows = padding_mask.all(dim=1)
        safe_mask = padding_mask.clone()
        if empty_rows.any():
            safe_mask[empty_rows, -1] = False

        positions = torch.arange(self.max_seq_len, device=sequences.device).unsqueeze(0)
        x = self.item_embedding(sequences) + self.position_embedding(positions)
        encoded = self.encoder(x, src_key_padding_mask=safe_mask)
        valid = (~safe_mask).float().unsqueeze(-1)
        pooled = (encoded * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        if empty_rows.any():
            pooled[empty_rows] = self.cold_user
        return nn.functional.normalize(self.projection(self.norm(pooled)), dim=-1)

    def item_vectors(self) -> torch.Tensor:
        return nn.functional.normalize(self.item_embedding.weight[1:], dim=-1)


class CrossNetwork(nn.Module):
    def __init__(self, input_dim: int, num_layers: int = 3):
        super().__init__()
        self.weights = nn.ParameterList(
            [nn.Parameter(torch.empty(input_dim)) for _ in range(num_layers)]
        )
        self.biases = nn.ParameterList(
            [nn.Parameter(torch.zeros(input_dim)) for _ in range(num_layers)]
        )
        for weight in self.weights:
            nn.init.normal_(weight, mean=0.0, std=0.02)

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        x = x0
        for weight, bias in zip(self.weights, self.biases):
            xw = torch.matmul(x, weight).unsqueeze(1)
            x = x0 * xw + bias + x
        return x


class MTLDCNRanker(nn.Module):
    def __init__(self, embedding_dim: int, dense_dim: int, hidden_dim: int = 192):
        super().__init__()
        input_dim = embedding_dim * 3 + dense_dim
        self.cross = CrossNetwork(input_dim=input_dim, num_layers=3)
        self.deep = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.08),
        )
        joint_dim = input_dim + hidden_dim // 2
        self.click_head = nn.Linear(joint_dim, 1)
        self.like_head = nn.Linear(joint_dim, 1)
        self.watch_head = nn.Linear(joint_dim, 1)

    def forward(
        self,
        user_vectors: torch.Tensor,
        item_vectors: torch.Tensor,
        dense_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x0 = torch.cat(
            [user_vectors, item_vectors, user_vectors * item_vectors, dense_features],
            dim=-1,
        )
        joint = torch.cat([self.cross(x0), self.deep(x0)], dim=-1)
        return (
            self.click_head(joint).squeeze(-1),
            self.like_head(joint).squeeze(-1),
            self.watch_head(joint).squeeze(-1),
        )
