from rs_project.lib.json_sanitize import clean_records
from rs_project.repositories.videos_repo import VideosRepository


class VideosService:
    def __init__(self, repo: VideosRepository):
        self.repo = repo

    def list(self, limit: int = 50) -> list[dict]:
        return clean_records(self.repo.list().head(limit).to_dict(orient="records"))
