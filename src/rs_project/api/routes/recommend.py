from fastapi import APIRouter, Depends, HTTPException, Query

from rs_project.services.recommend_service import RecommendService
from rs_project.api.dependencies import get_recommend_service

router = APIRouter(prefix="/recommend", tags=["recommendations"])


@router.get("/{user_id}")
def recommend(
    user_id: str,
    k: int = Query(default=12, ge=1, le=50),
    service: RecommendService = Depends(get_recommend_service),
):
    try:
        return {"user_id": user_id, "items": service.recommend(user_id, k=k)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

