import argparse
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from rs_project.config.settings import get_settings
from rs_project.ml.training.evaluate import evaluate_recommender
from rs_project.ml.training.train import train_from_csv
from rs_project.pipeline.generate_dataset import SyntheticDatasetGenerator
from rs_project.pipeline.steps.fetch_youtube import YouTubeCatalogFetcher, load_playlist_specs
from rs_project.pipeline.synthetic_config import SyntheticConfig


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch YouTube videos, synthesize users/interactions, train, and evaluate."
    )
    parser.add_argument("--spec", type=Path, required=True, help="Spreadsheet CSV with channels/playlists.")
    parser.add_argument("--users", type=int, default=2000, help="Number of synthetic users to generate.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None, help="Processed data output directory.")
    parser.add_argument("--start-date", type=str, default=None, help="Synthetic window start date YYYY-MM-DD.")
    args = parser.parse_args()

    settings = get_settings()
    if not settings.youtube_api_key:
        raise SystemExit("Set YOUTUBE_API_KEY in .env before building the real project.")

    output_dir = args.out or settings.data_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    start_date = (
        datetime.strptime(args.start_date, "%Y-%m-%d")
        if args.start_date
        else datetime.now() - timedelta(days=90)
    )

    print("[1/4] Reading spreadsheet and fetching YouTube catalog...")
    specs = load_playlist_specs(args.spec)
    if not specs:
        raise SystemExit("No valid playlist/channel rows were found in the spreadsheet.")
    videos_path = output_dir / "videos.csv"
    try:
        videos = YouTubeCatalogFetcher(settings.youtube_api_key, seed=args.seed).fetch_playlists(
            specs,
            videos_path,
        )
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    if videos.empty:
        raise SystemExit("YouTube fetch returned zero videos.")
    print(f"      fetched {len(videos)} unique videos from {len(specs)} spreadsheet rows")

    print("[2/4] Synthesizing users and interactions around the real catalog...")
    config = replace(
        SyntheticConfig(seed=args.seed, num_users=args.users, num_videos=len(videos)),
        start_date=start_date,
    )
    paths = SyntheticDatasetGenerator(config).save_from_videos(videos, output_dir)
    users = pd.read_csv(paths["users"])
    interactions = pd.read_csv(paths["interactions"])
    print(f"      users: {len(users)}")
    print(f"      interactions: {len(interactions)}")
    print(f"      data directory: {output_dir}")

    print("[3/4] Training PyTorch two-stage recommender...")
    train_metrics = train_from_csv(output_dir, settings.model_path)
    print(f"      saved model: {settings.model_path}")
    for name, value in train_metrics.items():
        _print_metric(name, value)

    print("[4/4] Evaluating saved model and clean temporal split...")
    eval_metrics = evaluate_recommender(output_dir, settings.model_path)
    for name, value in eval_metrics.items():
        _print_metric(name, value)


def _print_metric(name: str, value) -> None:
    if isinstance(value, (int, float)):
        print(f"      {name}: {value:.4f}")
    else:
        print(f"      {name}: {value}")


if __name__ == "__main__":
    main()
