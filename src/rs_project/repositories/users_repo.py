from __future__ import annotations

from pathlib import Path

import pandas as pd


class UsersRepository:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir

    def list(self) -> pd.DataFrame:
        return pd.read_csv(self.data_dir / "users.csv")

    def get(self, user_id: str) -> dict:
        users = self.list()
        match = users[users["user_id"] == user_id]
        if match.empty:
            raise KeyError(user_id)
        return match.iloc[0].to_dict()
