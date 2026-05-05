from __future__ import annotations

from pathlib import Path

import pandas as pd


class EventsRepository:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir

    def list(self) -> pd.DataFrame:
        return pd.read_csv(self.data_dir / "interactions.csv")

    def for_user(self, user_id: str) -> pd.DataFrame:
        events = self.list()
        return events[events["user_id"] == user_id].sort_values("timestamp")
