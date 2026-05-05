import argparse
from pathlib import Path

from rs_project.config.settings import get_settings
from rs_project.pipeline.steps.fetch_youtube import YouTubeCatalogFetcher, load_playlist_specs


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch real YouTube playlist metadata into videos.csv.")
    parser.add_argument("--spec", type=Path, required=True, help="CSV with topic,channel_name,playlist_id,max_videos")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    settings = get_settings()
    if not settings.youtube_api_key:
        raise SystemExit("Set YOUTUBE_API_KEY in .env before fetching YouTube data.")
    output = args.out or settings.data_dir / "videos.csv"
    specs = load_playlist_specs(args.spec)
    try:
        df = YouTubeCatalogFetcher(settings.youtube_api_key).fetch_playlists(specs, output)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"saved {len(df)} videos to {output}")


if __name__ == "__main__":
    main()
