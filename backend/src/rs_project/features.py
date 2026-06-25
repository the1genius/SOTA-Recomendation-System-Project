"""Feature engineering and PyTorch dataset/loader factories."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


def load_feature_table(datasets_dir: Path) -> pd.DataFrame:
    """
    Purpose: Join users, videos, and interactions into a single modeling table.
    Inputs: `datasets_dir: Path`.
    Outputs: `pd.DataFrame` value produced by the workflow.
    """
    users = pd.read_csv(datasets_dir / "users.csv")
    videos = pd.read_csv(datasets_dir / "videos.csv")
    interactions = pd.read_csv(datasets_dir / "interactions.csv")
    return interactions.merge(users, on="user_id", how="left").merge(
        videos, on="video_id", how="left"
    )


def train_val_test_split(
    df: pd.DataFrame,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    seed: int = 42,
    group_cols: list[str] | tuple[str, ...] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Purpose: Split rows or session groups into train, validation, and test partitions.
    Inputs: `df: pd.DataFrame`, `val_frac: float`, `test_frac: float`, `seed: int`, `group_cols: list[str] | tuple[str, ...] | None`.
    Outputs: `tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]` value produced by the workflow.
    """
    rng = np.random.default_rng(seed)

    if group_cols is None and "session_id" in df.columns:
        group_cols = ["user_id", "session_id"] if "user_id" in df.columns else ["session_id"]

    if group_cols:
        group_cols = list(group_cols)
        groups = df[group_cols].drop_duplicates().reset_index(drop=True)
        idx = rng.permutation(len(groups))
        n_test = int(len(groups) * test_frac)
        n_val = int(len(groups) * val_frac)

        row_keys = pd.MultiIndex.from_frame(df[group_cols])
        test_keys = pd.MultiIndex.from_frame(groups.iloc[idx[:n_test]][group_cols])
        val_keys = pd.MultiIndex.from_frame(groups.iloc[idx[n_test : n_test + n_val]][group_cols])

        test_mask = row_keys.isin(test_keys)
        val_mask = row_keys.isin(val_keys)
        train_mask = ~(test_mask | val_mask)

        return (
            df.loc[train_mask].reset_index(drop=True),
            df.loc[val_mask].reset_index(drop=True),
            df.loc[test_mask].reset_index(drop=True),
        )

    idx = rng.permutation(len(df))
    n_test = int(len(df) * test_frac)
    n_val = int(len(df) * val_frac)
    return (
        df.iloc[idx[n_test + n_val :]].reset_index(drop=True),
        df.iloc[idx[n_test : n_test + n_val]].reset_index(drop=True),
        df.iloc[idx[:n_test]].reset_index(drop=True),
    )


class SessionDataset(Dataset):

    """
    Purpose: Provide session-history examples for next-item prediction models.
    Inputs: Constructor arguments documented on `__init__`, or subclass implementations.
    Outputs: Instances of `SessionDataset` for use in feature engineering and PyTorch data loading.
    """
    def __init__(
        self,
        sessions: list[list[int]],
        targets: list[int],
        max_length: int | None = None,
        padding_idx: int = 0,
    ):
        """
        Purpose: Initialize `SessionDataset` with its configuration and cached state.
        Inputs: Instance state plus `sessions: list[list[int]]`, `targets: list[int]`, `max_length: int | None`, `padding_idx: int`.
        Outputs: None; initializes instance attributes or test fixture state.
        """
        self.sessions = sessions
        self.targets = targets
        self.max_length = max_length
        self.padding_idx = padding_idx

    def __len__(self) -> int:
        """
        Purpose: Implement `len` behavior for feature engineering and PyTorch data loading.
        Inputs: Instance or class state only; no external call arguments.
        Outputs: Integer count of examples available from the dataset.
        """
        return len(self.sessions)

    def __getitem__(self, idx: int) -> dict:
        """
        Purpose: Implement `getitem` behavior for feature engineering and PyTorch data loading.
        Inputs: Instance state plus `idx: int`.
        Outputs: One indexed example dictionary or tensor payload.
        """
        session = self.sessions[idx]
        if self.max_length is None:
            return {
                "sessions": torch.tensor(session, dtype=torch.long),
                "targets": torch.tensor(self.targets[idx], dtype=torch.long),
            }

        session = session[-self.max_length :]
        pad = self.max_length - len(session)
        return {
            "sessions": torch.tensor([self.padding_idx] * pad + session, dtype=torch.long),
            "targets": torch.tensor(self.targets[idx], dtype=torch.long),
            "mask": torch.tensor([False] * pad + [True] * len(session), dtype=torch.bool),
        }


class BPRDataset(Dataset):

    """
    Purpose: Provide user, positive item, and sampled negative item triples for BPR training.
    Inputs: Constructor arguments documented on `__init__`, or subclass implementations.
    Outputs: Instances of `BPRDataset` for use in feature engineering and PyTorch data loading.
    """
    def __init__(self, df: pd.DataFrame):
        """
        Purpose: Initialize `BPRDataset` with its configuration and cached state.
        Inputs: Instance state plus `df: pd.DataFrame`.
        Outputs: None; initializes instance attributes or test fixture state.
        """
        self.user_ids = torch.tensor(df["user_id"].values, dtype=torch.long)
        self.pos_ids = torch.tensor(df["video_id"].values, dtype=torch.long)
        self.neg_lists = [
            _parse_negative_ids(val) or [-1]
            for val in df["neg_video_ids"]
        ]

    def __len__(self) -> int:
        """
        Purpose: Implement `len` behavior for feature engineering and PyTorch data loading.
        Inputs: Instance or class state only; no external call arguments.
        Outputs: Integer count of examples available from the dataset.
        """
        return len(self.user_ids)

    def __getitem__(self, idx: int) -> dict:
        """
        Purpose: Implement `getitem` behavior for feature engineering and PyTorch data loading.
        Inputs: Instance state plus `idx: int`.
        Outputs: One indexed example dictionary or tensor payload.
        """
        negs = self.neg_lists[idx]
        neg_id = negs[int(torch.randint(len(negs), (1,)))]
        return {
            "user_id": self.user_ids[idx],
            "item_id": self.pos_ids[idx],
            "neg_id": torch.tensor(neg_id, dtype=torch.long),
        }


class MTLImpressionDataset(Dataset):

    """
    Purpose: Expand positives and negatives into multi-task impression examples.
    Inputs: Constructor arguments documented on `__init__`, or subclass implementations.
    Outputs: Instances of `MTLImpressionDataset` for use in feature engineering and PyTorch data loading.
    """
    def __init__(self, df: pd.DataFrame):
        """
        Purpose: Initialize `MTLImpressionDataset` with its configuration and cached state.
        Inputs: Instance state plus `df: pd.DataFrame`.
        Outputs: None; initializes instance attributes or test fixture state.
        """
        user_values = df["user_id"].to_numpy(dtype=np.int64)
        pos_values = df["video_id"].to_numpy(dtype=np.int64)
        avd_values = df["watch_fraction"].to_numpy(dtype=np.float32)
        like_values = df["liked"].to_numpy(dtype=np.float32)

        neg_lists = [_parse_negative_ids(value) for value in df["neg_video_ids"]]
        counts = np.fromiter((1 + len(negs) for negs in neg_lists), dtype=np.int64)
        total = int(counts.sum())

        user_ids = np.empty(total, dtype=np.int64)
        item_ids = np.empty(total, dtype=np.int64)
        ctr = np.zeros(total, dtype=np.float32)
        avd = np.zeros(total, dtype=np.float32)
        like_probability = np.zeros(total, dtype=np.float32)

        cursor = 0
        for user_id, pos_id, watch, liked, negs in zip(
            user_values, pos_values, avd_values, like_values, neg_lists, strict=True
        ):
            end = cursor + 1 + len(negs)
            user_ids[cursor:end] = user_id
            item_ids[cursor] = pos_id
            ctr[cursor] = 1.0
            avd[cursor] = watch
            like_probability[cursor] = liked
            if negs:
                item_ids[cursor + 1 : end] = np.asarray(negs, dtype=np.int64)
            cursor = end

        self.user_ids, self.item_ids, self.ctr, self.avd, self.like_probability = map(
            torch.from_numpy, (user_ids, item_ids, ctr, avd, like_probability)
        )

    def __len__(self) -> int:
        """
        Purpose: Implement `len` behavior for feature engineering and PyTorch data loading.
        Inputs: Instance or class state only; no external call arguments.
        Outputs: Integer count of examples available from the dataset.
        """
        return len(self.user_ids)

    def __getitem__(self, idx: int) -> dict:
        """
        Purpose: Implement `getitem` behavior for feature engineering and PyTorch data loading.
        Inputs: Instance state plus `idx: int`.
        Outputs: One indexed example dictionary or tensor payload.
        """
        return {
            "user_id": self.user_ids[idx],
            "item_id": self.item_ids[idx],
            "ctr": self.ctr[idx],
            "avd": self.avd[idx],
            "like_probability": self.like_probability[idx],
        }


def make_bpr_loader(
    df: pd.DataFrame,
    batch_size: int = 256,
    shuffle: bool = True,
    **kwargs,
) -> DataLoader:
    """
    Purpose: Create a DataLoader for Bayesian personalized ranking batches.
    Inputs: `df: pd.DataFrame`, `batch_size: int`, `shuffle: bool`, `**kwargs`.
    Outputs: `DataLoader` value produced by the workflow.
    """
    return DataLoader(BPRDataset(df), batch_size=batch_size, shuffle=shuffle, **kwargs)


def make_mtl_impression_loader(
    df: pd.DataFrame,
    batch_size: int = 256,
    shuffle: bool = True,
    **kwargs,
) -> DataLoader:
    """
    Purpose: Create a DataLoader for multi-task impression-level batches.
    Inputs: `df: pd.DataFrame`, `batch_size: int`, `shuffle: bool`, `**kwargs`.
    Outputs: `DataLoader` value produced by the workflow.
    """
    return DataLoader(MTLImpressionDataset(df), batch_size=batch_size, shuffle=shuffle, **kwargs)


def make_session_loader(
    sessions: list[list[int]],
    targets: list[int],
    batch_size: int = 256,
    shuffle: bool = True,
    max_length: int | None = None,
    padding_idx: int = 0,
    **kwargs,
) -> DataLoader:
    """
    Purpose: Create a DataLoader for session-sequence next-item batches.
    Inputs: `sessions: list[list[int]]`, `targets: list[int]`, `batch_size: int`, `shuffle: bool`, `max_length: int | None`, `padding_idx: int`, `**kwargs`.
    Outputs: `DataLoader` value produced by the workflow.
    """
    dataset = SessionDataset(sessions, targets, max_length=max_length, padding_idx=padding_idx)
    if max_length is None:
        kwargs.setdefault(
            "collate_fn", lambda batch: _session_collate(batch, padding_idx=padding_idx)
        )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, **kwargs)


def _parse_negative_ids(value) -> list[int]:
    """
    Purpose: Parse pipe-delimited negative video identifiers.
    Inputs: `value`.
    Outputs: `list[int]` value produced by the workflow.
    """
    return [int(x) for x in str(value).split("|") if x.strip().isdigit()]


def _session_collate(batch: list[dict], padding_idx: int = 0) -> dict:
    """
    Purpose: Pad variable-length session examples into a batch tensor.
    Inputs: `batch: list[dict]`, `padding_idx: int`.
    Outputs: `dict` value produced by the workflow.
    """
    max_length = max(len(item["sessions"]) for item in batch)
    sessions = torch.full((len(batch), max_length), padding_idx, dtype=torch.long)
    mask = torch.zeros((len(batch), max_length), dtype=torch.bool)
    targets = torch.empty(len(batch), dtype=torch.long)

    for i, item in enumerate(batch):
        seq = item["sessions"]
        sessions[i, : len(seq)] = seq
        mask[i, : len(seq)] = True
        targets[i] = item["targets"]

    return {"sessions": sessions, "targets": targets, "mask": mask}


def build_sessions(
    df: pd.DataFrame,
    min_length: int = 2,
) -> tuple[list[list[int]], list[int]]:
    """
    Purpose: Convert interaction histories into next-item prediction sequences.
    Inputs: `df: pd.DataFrame`, `min_length: int`.
    Outputs: `tuple[list[list[int]], list[int]]` value produced by the workflow.
    """
    sessions: list[list[int]] = []
    targets: list[int] = []

    if "session_id" in df.columns and "step" in df.columns:
        grouped = df.sort_values(["user_id", "session_id", "step"]).groupby(
            ["user_id", "session_id"], sort=False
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
