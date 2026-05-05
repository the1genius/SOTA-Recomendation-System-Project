from pathlib import Path

from rs_project.pipeline.generate_dataset import SyntheticDatasetGenerator
from rs_project.pipeline.synthetic_config import SyntheticConfig


def run_pipeline(output_dir: Path, videos: int, users: int, seed: int = 42) -> dict[str, Path]:
    config = SyntheticConfig(seed=seed, num_videos=videos, num_users=users)
    return SyntheticDatasetGenerator(config).save(output_dir)

