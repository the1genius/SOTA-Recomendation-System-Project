"""Command-line entry point for synthetic dataset generation."""

from __future__ import annotations

from rs_project.config import settings
from rs_project.data_generation.interactions import generate_interactions
from rs_project.data_generation.users import generate_users
from rs_project.data_generation.videos import generate_videos

VIDEO_COLUMNS = (
    "video_id",
    "channel_name",
    "topic",
    "title",
    "description",
    "duration_sec",
    "view_count",
    "ctr",
    "avd_sec",
    "avd_fraction",
    "entertainment_score",
    "publish_date",
    "click_score",
    "watch_score",
    "thumbnail_url",
)


def main() -> None:
    """
    Purpose: Parse command-line arguments and run the module workflow.
    Inputs: None.
    Outputs: None; performs command-line side effects for the requested workflow.
    """
    out = settings.datasets_dir
    out.mkdir(parents=True, exist_ok=True)
    seed = settings.random_seed

    print(f"Generating {settings.synthetic_num_videos} videos ...")
    videos_df = generate_videos(settings.synthetic_num_videos, seed=seed)
    videos_df[list(VIDEO_COLUMNS)].to_csv(out / "videos.csv", index=False)
    print(f"  -> {len(videos_df)} videos")

    print(f"Generating {settings.synthetic_num_users} users ...")
    users_df = generate_users(settings.synthetic_num_users, seed=seed)
    users_df.to_csv(out / "users.csv", index=False)
    print(f"  -> {len(users_df)} users")

    print("Generating interactions ...")
    interactions_df = generate_interactions(videos_df, users_df, seed=seed)
    interactions_df.to_csv(out / "interactions.csv", index=False)
    print(
        f"  -> {len(interactions_df)} interactions "
        f"({interactions_df['session_id'].nunique()} sessions, "
        f"{interactions_df['user_id'].nunique()} active users)"
    )

    print("Done.")


if __name__ == "__main__":
    main()
