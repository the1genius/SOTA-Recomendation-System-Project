import argparse

from rs_project.config.settings import get_settings
from rs_project.pipeline.run_pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", type=int, default=800)
    parser.add_argument("--users", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    settings = get_settings()
    paths = run_pipeline(settings.data_dir, videos=args.videos, users=args.users, seed=args.seed)
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()

