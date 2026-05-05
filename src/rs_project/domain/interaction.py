from pydantic import BaseModel


class Interaction(BaseModel):
    user_id: str
    video_id: str
    session_id: str
    timestamp: str
    watch_fraction: float
    liked: int
    neg_video_ids: str = "none"
    candidate_pool_size: int

