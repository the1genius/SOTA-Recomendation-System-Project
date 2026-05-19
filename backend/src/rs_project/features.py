"""Feature engineering and PyTorch dataset/loader factories."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


def load_feature_table(datasets_dir: Path) -> pd.DataFrame:
    """Join users, videos, and interactions into one flat feature table."""
    users = pd.read_csv(datasets_dir / "users.csv")
    videos = pd.read_csv(datasets_dir / "videos.csv")
    interactions = pd.read_csv(datasets_dir / "interactions.csv")
    return (
        interactions
        .merge(users, on="user_id", how="left")
        .merge(videos, on="video_id", how="left")
    )


def encode_categoricals(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Label-encode categorical columns; returns updated df and the label mappings."""
    df = df.copy()
    mappings: dict[str, dict] = {}
    for col in cols:
        cat = df[col].astype("category")
        mappings[col] = dict(enumerate(cat.cat.categories))
        df[col] = cat.cat.codes
    return df, mappings


def train_val_test_split(
    df: pd.DataFrame,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Random stratified-free split — swap for time-based split on real data."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    n_test = int(len(df) * test_frac)
    n_val = int(len(df) * val_frac)
    return (
        df.iloc[idx[n_test + n_val:]].reset_index(drop=True),
        df.iloc[idx[n_test : n_test + n_val]].reset_index(drop=True),
        df.iloc[idx[:n_test]].reset_index(drop=True),
    )


# ── PyTorch datasets & loaders ────────────────────────────────────────────────

class InteractionDataset(Dataset):
    """Row-level user / item / target dataset for Two-Tower and MTL-DCN."""

    def __init__(self, df: pd.DataFrame, target_col: str = "watch_fraction"):
        self.user_ids = torch.tensor(df["user_id"].values, dtype=torch.long)
        self.item_ids = torch.tensor(df["video_id"].values, dtype=torch.long)
        self.targets = torch.tensor(df[target_col].values, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.user_ids)

    def __getitem__(self, idx: int) -> dict:
        return {
            "user_id": self.user_ids[idx],
            "item_id": self.item_ids[idx],
            "target": self.targets[idx],
        }


class SessionDataset(Dataset):
    """Session-level dataset for the Transformer model."""

    def __init__(
        self,
        sessions: list[list[int]],
        targets: list[int],
        max_length: int = 100,
        padding_idx: int = 0,
    ):
        self.sessions = sessions
        self.targets = targets
        self.max_length = max_length
        self.padding_idx = padding_idx

    def __len__(self) -> int:
        return len(self.sessions)

    def __getitem__(self, idx: int) -> dict:
        session = self.sessions[idx][-self.max_length :]
        pad = self.max_length - len(session)
        return {
            "sessions": torch.tensor([self.padding_idx] * pad + session, dtype=torch.long),
            "targets": torch.tensor(self.targets[idx], dtype=torch.long),
            "mask": torch.tensor([False] * pad + [True] * len(session), dtype=torch.bool),
        }


def make_interaction_loader(
    df: pd.DataFrame,
    batch_size: int = 256,
    shuffle: bool = True,
    **kwargs,
) -> DataLoader:
    return DataLoader(InteractionDataset(df), batch_size=batch_size, shuffle=shuffle, **kwargs)


def make_session_loader(
    sessions: list[list[int]],
    targets: list[int],
    batch_size: int = 256,
    shuffle: bool = True,
    **kwargs,
) -> DataLoader:
    return DataLoader(SessionDataset(sessions, targets), batch_size=batch_size, shuffle=shuffle, **kwargs)


def build_sessions(
    df: pd.DataFrame,
    min_length: int = 2,
) -> tuple[list[list[int]], list[int]]:
    """Build (history, next_item) pairs for transformer training.

    If the DataFrame has session_id + step columns (produced by the v9 synthetic
    generator) each (user, session) is treated as an independent sequence.
    Otherwise items are grouped by user_id in row order.
    """
    sessions: list[list[int]] = []
    targets: list[int] = []

    if "session_id" in df.columns and "step" in df.columns:
        grouped = (
            df.sort_values(["user_id", "session_id", "step"])
            .groupby(["user_id", "session_id"], sort=False)
        )
        for _, group in grouped:
            items = group["video_id"].tolist()
            for i in range(min_length, len(items) + 1):
                sessions.append(items[: i - 1])
                targets.append(items[i - 1])
    else:
        for _, group in df.groupby("user_id"):
            items = group["video_id"].tolist()
            for i in range(min_length, len(items) + 1):
                sessions.append(items[: i - 1])
                targets.append(items[i - 1])

    return sessions, targets
