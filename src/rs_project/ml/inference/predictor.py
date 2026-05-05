from functools import lru_cache

from rs_project.config.settings import get_settings
from rs_project.ml.models.two_stage import TwoStageRecommender


@lru_cache
def get_predictor() -> TwoStageRecommender:
    settings = get_settings()
    return TwoStageRecommender.load(settings.model_path)

