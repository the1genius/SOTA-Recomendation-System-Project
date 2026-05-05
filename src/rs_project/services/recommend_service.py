from rs_project.ml.models.two_stage import TwoStageRecommender
from rs_project.lib.json_sanitize import clean_record
from rs_project.repositories.videos_repo import VideosRepository


class RecommendService:
    def __init__(self, predictor: TwoStageRecommender, videos_repo: VideosRepository):
        self.predictor = predictor
        self.videos_repo = videos_repo

    def recommend(self, user_id: str, k: int = 12) -> list[dict]:
        recs = self.predictor.recommend(user_id, k=k)
        videos = self.videos_repo.by_ids([rec.video_id for rec in recs])
        by_id = {row.video_id: row._asdict() for row in videos.itertuples(index=False)}
        payload = []
        for rec in recs:
            item = clean_record(by_id[rec.video_id])
            item.update(
                {
                    "score": rec.score,
                    "click_score": rec.click_score,
                    "like_score": rec.like_score,
                    "watch_score": rec.watch_score,
                    "reason": rec.reason,
                }
            )
            payload.append(item)
        return payload
