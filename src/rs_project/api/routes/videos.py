from fastapi import APIRouter, Depends, Query

from rs_project.api.dependencies import get_videos_service
from rs_project.services.videos_service import VideosService

router = APIRouter(prefix="/videos", tags=["videos"])


@router.get("")
def list_videos(limit: int = Query(default=50, ge=1, le=500), service: VideosService = Depends(get_videos_service)):
    return {"items": service.list(limit=limit)}

