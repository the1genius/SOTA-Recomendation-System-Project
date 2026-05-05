import argparse
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from rs_project.config.settings import get_settings
from rs_project.pipeline.generate_dataset import SyntheticDatasetGenerator
from rs_project.pipeline.synthetic_config import SyntheticConfig


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic users/interactions around an existing videos.csv catalog."
    )
    parser.add_argument("--videos", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--users", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start-date", type=str, default=None)
    args = parser.parse_args()

    settings = get_settings()
    videos_path = args.videos or settings.data_dir / "videos.csv"
    output_dir = args.out or settings.data_dir
    start_date = (
        datetime.strptime(args.start_date, "%Y-%m-%d")
        if args.start_date
        else datetime.now() - timedelta(days=90)
    )

    config = replace(
        SyntheticConfig(seed=args.seed, num_users=args.users),
        start_date=start_date,
    )
    videos = pd.read_csv(videos_path)
    paths = SyntheticDatasetGenerator(config).save_from_videos(videos, output_dir)
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
