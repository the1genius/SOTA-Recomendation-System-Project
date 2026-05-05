from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class PairDataset(Dataset):
    def __init__(
        self,
        sequences: np.ndarray,
        item_ids: np.ndarray,
        clicked: np.ndarray,
        liked: np.ndarray | None = None,
        watch_fraction: np.ndarray | None = None,
        dense_features: np.ndarray | None = None,
    ):
        self.sequences = torch.as_tensor(sequences, dtype=torch.long)
        self.item_ids = torch.as_tensor(item_ids, dtype=torch.long)
        self.clicked = torch.as_tensor(clicked, dtype=torch.float32)
        self.liked = torch.as_tensor(
            np.zeros_like(clicked) if liked is None else liked,
            dtype=torch.float32,
        )
        self.watch_fraction = torch.as_tensor(
            np.zeros_like(clicked) if watch_fraction is None else watch_fraction,
            dtype=torch.float32,
        )
        self.dense_features = None
        if dense_features is not None:
            self.dense_features = torch.as_tensor(dense_features, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.item_ids)

    def __getitem__(self, idx: int):
        if self.dense_features is None:
            return self.sequences[idx], self.item_ids[idx], self.clicked[idx]
        return (
            self.sequences[idx],
            self.item_ids[idx],
            self.dense_features[idx],
            self.clicked[idx],
            self.liked[idx],
            self.watch_fraction[idx],
        )
