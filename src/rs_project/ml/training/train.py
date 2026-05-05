from pathlib import Path

import pandas as pd

from rs_project.ml.models.two_stage import TwoStageRecommender


def train_from_csv(data_dir: Path, model_path: Path) -> dict[str, float]:
    videos = pd.read_csv(data_dir / "videos.csv")
    users = pd.read_csv(data_dir / "users.csv")
    interactions = pd.read_csv(data_dir / "interactions.csv")
    model = TwoStageRecommender()
    metrics = model.fit(videos, users, interactions)
    model.save(model_path)
    return metrics

