from __future__ import annotations

from pathlib import Path

import pandas as pd


class VideosRepository:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir

    def list(self) -> pd.DataFrame:
        return pd.read_csv(self.data_dir / "videos.csv")

    def by_ids(self, video_ids: list[str]) -> pd.DataFrame:
        videos = self.list()
        order = {video_id: i for i, video_id in enumerate(video_ids)}
        return videos[videos["video_id"].isin(video_ids)].assign(_order=lambda df: df["video_id"].map(order)).sort_values("_order").drop(columns="_order")
