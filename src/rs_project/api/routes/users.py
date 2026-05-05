from fastapi import APIRouter, Depends, HTTPException

from rs_project.api.dependencies import get_events_repo, get_users_repo, get_videos_repo
from rs_project.repositories.events_repo import EventsRepository
from rs_project.repositories.users_repo import UsersRepository
from rs_project.repositories.videos_repo import VideosRepository
from rs_project.lib.json_sanitize import clean_record, clean_records

router = APIRouter(prefix="/users", tags=["users"])


@router.get("")
def list_users(repo: UsersRepository = Depends(get_users_repo)):
    return {"items": repo.list().head(200).to_dict(orient="records")}


@router.get("/{user_id}")
def get_user(
    user_id: str,
    users_repo: UsersRepository = Depends(get_users_repo),
    events_repo: EventsRepository = Depends(get_events_repo),
    videos_repo: VideosRepository = Depends(get_videos_repo),
):
    try:
        user = users_repo.get(user_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown user_id: {user_id}") from exc
    history = events_repo.for_user(user_id).tail(20)
    if not history.empty:
        videos = videos_repo.by_ids(history["video_id"].astype(str).tolist())
        history = history.merge(
            videos[
                [
                    "video_id",
                    "title",
                    "channel_name",
                    "topic",
                    "thumbnail_url",
                    "duration_sec",
                ]
            ],
            on="video_id",
            how="left",
        )
    return {
        "user": clean_record(user),
        "recent_history": clean_records(history.to_dict(orient="records")),
    }
