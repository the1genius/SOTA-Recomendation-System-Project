from pydantic import BaseModel


class User(BaseModel):
    user_id: str
    user_type: str
    age_group: str
    gender: str
    watcher_type: str
    primary_topic: str
    secondary_topic: str
    explore_rate: float
    entertainment_pref: float
    user_concepts: str = "none"

