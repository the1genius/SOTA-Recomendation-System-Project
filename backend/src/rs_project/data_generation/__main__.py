"""Orchestrator: generate all datasets in dependency order.

Run via:
    python -m rs_project.data_generation
"""
from rs_project.config import settings
from rs_project.data_generation.interactions import save_interactions
from rs_project.data_generation.users import save_users
from rs_project.data_generation.videos import save_videos


def main():
    out = settings.datasets_dir
    out.mkdir(parents=True, exist_ok=True)

    save_users(settings.num_users, out / "users.csv", settings.random_seed)
    save_videos(settings.num_videos, out / "videos.csv", settings.random_seed)
    save_interactions(
        settings.num_users,
        settings.num_videos,
        settings.num_interactions,
        out / "interactions.csv",
        settings.random_seed,
    )
    print("All datasets generated.")


if __name__ == "__main__":
    main()
