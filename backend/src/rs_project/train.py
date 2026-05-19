"""Training entry point.

Usage:
    python -m rs_project.train --model two_tower
    python -m rs_project.train --model transformer --epochs 5
"""
from __future__ import annotations

import argparse
import pickle

from rs_project.config import settings
from rs_project.features import (
    build_sessions,
    load_feature_table,
    make_interaction_loader,
    make_session_loader,
    train_val_test_split,
)
from rs_project.model import MTLDCN, TwoTower, TransformerSessionEncoder

_REGISTRY = {
    "two_tower": TwoTower,
    "mtl_dcn": MTLDCN,
    "transformer": TransformerSessionEncoder,
}


def train(model_name: str = "two_tower", epochs: int | None = None, lr: float | None = None):
    df = load_feature_table(settings.datasets_dir)
    train_df, _, _ = train_val_test_split(df, seed=settings.random_seed)

    num_users = int(df["user_id"].max()) + 1
    num_items = int(df["video_id"].max()) + 1

    if model_name == "two_tower":
        model = TwoTower(num_users=num_users, num_items=num_items, embedding_dim=settings.embedding_dim)
        loader = make_interaction_loader(train_df, batch_size=settings.batch_size)
    elif model_name == "transformer":
        model = TransformerSessionEncoder(num_items=num_items, embedding_dim=settings.embedding_dim)
        sessions, targets = build_sessions(train_df)
        loader = make_session_loader(sessions, targets, batch_size=settings.batch_size)
    elif model_name == "mtl_dcn":
        model = MTLDCN(
            categorical_cardinalities={"user_id": num_users, "video_id": num_items},
            embedding_dim=settings.embedding_dim,
        )
        loader = make_interaction_loader(train_df, batch_size=settings.batch_size)
    else:
        raise ValueError(f"Unknown model: {model_name!r}")

    model.fit(
        loader,
        epochs=epochs or settings.epochs,
        lr=lr or settings.learning_rate,
        device=settings.device,
    )

    out = settings.artifacts_dir / f"{model_name}.pkl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(model, f)
    print(f"Saved → {out}")
    return model


def main():
    parser = argparse.ArgumentParser(description="Train a recommender model.")
    parser.add_argument("--model", default="two_tower", choices=list(_REGISTRY))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    args = parser.parse_args()
    train(args.model, epochs=args.epochs, lr=args.lr)


if __name__ == "__main__":
    main()
