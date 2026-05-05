from functools import lru_cache

from rs_project.config.settings import get_settings
from rs_project.ml.inference.predictor import get_predictor
from rs_project.repositories.events_repo import EventsRepository
from rs_project.repositories.users_repo import UsersRepository
from rs_project.repositories.videos_repo import VideosRepository
from rs_project.services.recommend_service import RecommendService
from rs_project.services.videos_service import VideosService


@lru_cache
def get_videos_repo() -> VideosRepository:
    return VideosRepository(get_settings().data_dir)


@lru_cache
def get_users_repo() -> UsersRepository:
    return UsersRepository(get_settings().data_dir)


@lru_cache
def get_events_repo() -> EventsRepository:
    return EventsRepository(get_settings().data_dir)


def get_recommend_service() -> RecommendService:
    return RecommendService(get_predictor(), get_videos_repo())


def get_videos_service() -> VideosService:
    return VideosService(get_videos_repo())

