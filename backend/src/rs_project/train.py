"""Training entry point."""

from __future__ import annotations

import argparse
import pickle

import numpy as np
import torch

from rs_project.config import settings
from rs_project.features import (
    build_sessions,
    load_feature_table,
    make_bpr_loader,
    make_mtl_impression_loader,
    make_session_loader,
    train_val_test_split,
)
from rs_project.model import MTLDCN, TransformerSessionEncoder, TwoTower


def _load_text_emb(num_items: int) -> torch.Tensor | None:
    """
    Purpose: Load text embeddings when the processed dataset provides them.
    Inputs: `num_items: int`.
    Outputs: `torch.Tensor | None` value produced by the workflow.
    """
    emb_path = settings.datasets_dir / "video_embeddings.npy"
    ids_path = settings.datasets_dir / "video_embedding_ids.npy"
    if not (emb_path.exists() and ids_path.exists()):
        return None

    raw_emb = np.load(emb_path).astype(np.float32)
    raw_ids = np.load(ids_path).astype(np.int64)
    if len(raw_emb) != len(raw_ids):
        raise ValueError(
            f"Text embedding files are out of sync: {len(raw_emb)} embeddings for {len(raw_ids)} ids."
        )
    if raw_ids.min() < 0 or raw_ids.max() >= num_items:
        raise ValueError("Text embedding ids are outside the video catalog.")

    full = np.zeros((num_items, raw_emb.shape[1]), dtype=np.float32)
    full[raw_ids] = raw_emb
    print(f"Loaded text embeddings: {raw_emb.shape[1]}-dim for {len(raw_ids)} / {num_items} items")
    return torch.tensor(full)


MODEL_NAMES = ("two_tower", "mtl_dcn", "transformer")


def train(
    model_name: str = "two_tower",
    epochs: int | None = None,
    lr: float | None = None,
    patience: int | None = None,
    min_delta: float | None = None,
    early_stopping: bool = True,
):
    """
    Purpose: Train configured recommendation models and persist artifacts.
    Inputs: `model_name: str`, `epochs: int | None`, `lr: float | None`, `patience: int | None`, `min_delta: float | None`, `early_stopping: bool`.
    Outputs: The computed value used by the caller.
    """
    df = load_feature_table(settings.datasets_dir)
    train_df, val_df, _ = train_val_test_split(df, seed=settings.random_seed)

    num_users = int(df["user_id"].max()) + 1
    num_items = int(df["video_id"].max()) + 1

    device_setting = (settings.device or "auto").lower()
    if device_setting == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device_setting == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available; falling back to CPU.")
        device = "cpu"
    else:
        device = settings.device

    max_epochs = settings.epochs if epochs is None else epochs
    patience_value = settings.early_stopping_patience if patience is None else patience
    min_delta_value = settings.early_stopping_min_delta if min_delta is None else min_delta
    if not early_stopping:
        patience_value = None

    print(
        f"Training {model_name} on {device}: "
        f"max_epochs={max_epochs} patience={patience_value} min_delta={min_delta_value}"
    )

    if model_name == "two_tower":
        text_emb = _load_text_emb(num_items)
        model = TwoTower(
            num_users=num_users,
            num_items=num_items,
            embedding_dim=settings.embedding_dim,
            text_emb_matrix=text_emb,
        )
        print("Using BPR retrieval loss with sampled non-click negatives.")
        loader = make_bpr_loader(train_df, batch_size=settings.batch_size)
        validation_loader = make_bpr_loader(val_df, batch_size=settings.batch_size, shuffle=False)
    elif model_name == "transformer":
        sessions, targets = build_sessions(train_df)
        val_sessions, val_targets = build_sessions(val_df)
        model = TransformerSessionEncoder(
            num_items=num_items,
            embedding_dim=settings.embedding_dim,
            max_length=None,
            padding_idx=num_items,
            num_layers=1,
            feedforward_dim=128,
        )
        loader = make_session_loader(
            sessions,
            targets,
            batch_size=max(settings.batch_size, 1024),
            max_length=None,
            padding_idx=num_items,
        )
        validation_loader = (
            make_session_loader(
                val_sessions,
                val_targets,
                batch_size=max(settings.batch_size, 1024),
                shuffle=False,
                max_length=None,
                padding_idx=num_items,
            )
            if val_sessions
            else None
        )
        print(f"Session examples: train={len(sessions)} val={len(val_sessions)}")
    elif model_name == "mtl_dcn":
        model = MTLDCN(
            categorical_cardinalities={"user_id": num_users, "item_id": num_items},
            embedding_dim=settings.embedding_dim,
            task_names=("ctr", "avd", "like_probability"),
        )
        loader = make_mtl_impression_loader(train_df, batch_size=max(settings.batch_size, 2048))
        validation_loader = make_mtl_impression_loader(
            val_df, batch_size=max(settings.batch_size, 2048), shuffle=False
        )
        loss_fns = {
            "ctr": torch.nn.BCEWithLogitsLoss(),
            "avd": torch.nn.MSELoss(),
            "like_probability": torch.nn.BCEWithLogitsLoss(),
        }
    else:
        raise ValueError(f"Unknown model: {model_name!r}")

    fit_kwargs = {}
    if model_name == "mtl_dcn":
        fit_kwargs["loss_fns"] = loss_fns
    if validation_loader is not None:
        fit_kwargs.update(
            validation_data=validation_loader,
            early_stopping_patience=patience_value,
            early_stopping_min_delta=min_delta_value,
            restore_best_model=True,
        )

    model.fit(
        loader,
        epochs=max_epochs,
        lr=settings.learning_rate if lr is None else lr,
        weight_decay=settings.weight_decay,
        device=device,
        **fit_kwargs,
    )

    out = settings.artifacts_dir / f"{model_name}.pkl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(model, f)
    print(f"Saved -> {out}")
    return model


def main():
    """
    Purpose: Parse command-line arguments and run the module workflow.
    Inputs: None.
    Outputs: None; performs command-line side effects for the requested workflow.
    """
    parser = argparse.ArgumentParser(description="Train a recommender model.")
    parser.add_argument("--model", default="two_tower", choices=MODEL_NAMES)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--min-delta", type=float, default=None)
    parser.add_argument("--no-early-stopping", action="store_true")
    args = parser.parse_args()
    train(
        args.model,
        epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
        min_delta=args.min_delta,
        early_stopping=not args.no_early_stopping,
    )


if __name__ == "__main__":
    main()
