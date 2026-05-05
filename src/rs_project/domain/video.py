from pydantic import BaseModel


class Video(BaseModel):
    video_id: str
    title: str
    channel_name: str
    topic: str
    concepts: str = "none"
    duration_sec: int
    view_count: int
    ctr: float
    avd_fraction: float
    entertainment_score: float
    publish_date: str


class RecommendedVideo(Video):
    score: float
    click_score: float
    like_score: float
    watch_score: float
    reason: str

