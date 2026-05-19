"""FastAPI serving layer."""
from __future__ import annotations

import pickle
from contextlib import asynccontextmanager
from typing import Annotated, Any

import pandas as pd
import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rs_project.config import settings
from rs_project.model.content_based import ContentBasedRetriever

_models: dict = {}
_users: pd.DataFrame | None = None
_videos: pd.DataFrame | None = None
_interactions: pd.DataFrame | None = None
_content_retriever: ContentBasedRetriever | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _users, _videos, _interactions, _content_retriever

    for name in ("two_tower", "mtl_dcn", "transformer"):
        path = settings.artifacts_dir / f"{name}.pkl"
        if path.exists():
            with open(path, "rb") as f:
                _models[name] = pickle.load(f)

    try:
        _users = pd.read_csv(settings.datasets_dir / "users.csv")
        _videos = pd.read_csv(settings.datasets_dir / "videos.csv")
        _interactions = pd.read_csv(settings.datasets_dir / "interactions.csv")
    except FileNotFoundError:
        pass

    emb_path = settings.datasets_dir / "video_embeddings.npy"
    ids_path = settings.datasets_dir / "video_embedding_ids.npy"
    if emb_path.exists() and ids_path.exists():
        try:
            _content_retriever = ContentBasedRetriever(emb_path, ids_path)
        except Exception as exc:
            print(f"[warn] Could not load content embeddings: {exc}")

    yield
    _models.clear()
    _users = _videos = _interactions = _content_retriever = None


app = FastAPI(title="RS API", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic models ────────────────────────────────────────────────────────────

class UserSummary(BaseModel):
    user_id: str
    user_type: str
    primary_topic: str


class HistoryItem(BaseModel):
    session_id: int
    timestamp: str
    video_id: int
    title: str
    topic: str
    thumbnail_url: str
    watch_fraction: float


class UserDetail(BaseModel):
    user: dict[str, Any]
    recent_history: list[HistoryItem]


class VideoItem(BaseModel):
    video_id: int
    title: str
    topic: str
    channel_name: str
    duration_sec: int
    view_count: int
    click_score: float
    watch_score: float
    thumbnail_url: str


class RecommendResponse(BaseModel):
    user_id: int
    items: list[VideoItem]


class SessionRecommendRequest(BaseModel):
    session: list[int]
    watch_fractions: list[float] | None = None
    model_name: str = "content_based"
    k: int = settings.top_k


# ── Helpers ────────────────────────────────────────────────────────────────────

def _video_row(video_id: int) -> VideoItem:
    if _videos is not None and video_id < len(_videos):
        row = _videos.iloc[video_id]
        return VideoItem(
            video_id=video_id,
            title=str(row.get("title", f"Video {video_id}")),
            topic=str(row.get("topic", row.get("genre", "Unknown"))),
            channel_name=str(row.get("channel_name", f"Channel {video_id % 1000}")),
            duration_sec=int(row.get("duration_sec", 120)),
            view_count=int(row.get("view_count", 0)),
            click_score=float(row.get("click_score", 0.0)),
            watch_score=float(row.get("watch_score", 0.0)),
            thumbnail_url=str(row.get("thumbnail_url", "")),
        )
    return VideoItem(
        video_id=video_id,
        title=f"Video {video_id}",
        topic="Unknown",
        channel_name=f"Channel {video_id % 1000}",
        duration_sec=120,
        view_count=0,
        click_score=0.0,
        watch_score=0.0,
        thumbnail_url="",
    )


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    extras = ["content_based"] if _content_retriever is not None else []
    return {"status": "ok", "loaded_models": list(_models) + extras}


@app.get("/users", response_model=dict)
def list_users(limit: int = 200):
    if _users is None:
        raise HTTPException(status_code=503, detail="User data not loaded.")
    cols = ["user_id", "user_type", "primary_topic"]
    available = [c for c in cols if c in _users.columns]
    rows = _users[available].head(limit)
    # Ensure user_id is a string for the frontend
    items = rows.assign(user_id=rows["user_id"].astype(str)).to_dict(orient="records")
    if "user_type" not in _users.columns:
        for item in items:
            item.setdefault("user_type", "generalist")
            item.setdefault("primary_topic", "Tech")
    return {"items": items}


@app.get("/users/{user_id}", response_model=UserDetail)
def get_user(user_id: str):
    if _users is None:
        raise HTTPException(status_code=503, detail="User data not loaded.")

    try:
        uid_int = int(user_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="user_id must be an integer.")

    if uid_int >= len(_users):
        raise HTTPException(status_code=404, detail="User not found.")

    user_row = _users.iloc[uid_int].to_dict()
    user_row["user_id"] = user_id

    history: list[HistoryItem] = []
    if _interactions is not None and _videos is not None:
        user_ixn = _interactions[_interactions["user_id"] == uid_int].head(20)
        for i, (_, row) in enumerate(user_ixn.iterrows()):
            vid = int(row["video_id"])
            vrow = _video_row(vid)
            history.append(HistoryItem(
                session_id=i,
                timestamp=f"2025-{(i % 12) + 1:02d}-{(i % 28) + 1:02d}T12:00:00Z",
                video_id=vid,
                title=vrow.title,
                topic=vrow.topic,
                thumbnail_url=vrow.thumbnail_url,
                watch_fraction=float(row.get("watch_fraction", 0.0)),
            ))

    return UserDetail(user=user_row, recent_history=history)


@app.get("/recommend/{user_id}", response_model=RecommendResponse)
def recommend(
    user_id: int,
    k: Annotated[int, Query(ge=1, le=100)] = settings.top_k,
    model_name: str = "two_tower",
):
    """Return top-k video recommendations for a user (two_tower or mtl_dcn).

    For the transformer model use POST /recommend/session.
    """
    if model_name == "transformer":
        raise HTTPException(
            status_code=400,
            detail="Transformer requires session history. Use POST /recommend/session.",
        )

    model = _models.get(model_name)
    if model is None:
        raise HTTPException(status_code=503, detail=f"Model '{model_name}' not loaded.")

    with torch.no_grad():
        scores = model.predict([user_id]).squeeze(0)

    top = scores.topk(k)
    items = [_video_row(int(vid)) for vid in top.indices.tolist()]
    # Attach the model scores as watch_score override so the UI bar is meaningful
    for item, score in zip(items, top.values.tolist()):
        item.watch_score = max(0.0, min(1.0, float(score)))

    return RecommendResponse(user_id=user_id, items=items)


@app.post("/recommend/session", response_model=RecommendResponse)
def recommend_session(
    body: SessionRecommendRequest,
    user_id: int = 0,
):
    """Return top-k recommendations given an explicit item session.

    Supports model_name: "content_based" (default) or "transformer".
    """
    if body.model_name == "content_based" or (
        body.model_name == "transformer" and _content_retriever is not None and "transformer" not in _models
    ):
        if _content_retriever is None:
            raise HTTPException(
                status_code=503,
                detail="Content embeddings not loaded. Run embed_videos first.",
            )
        video_ids, scores = _content_retriever.recommend_from_session(
            body.session,
            watch_fractions=body.watch_fractions,
            k=body.k,
        )
        items = [_video_row(vid) for vid in video_ids]
        for item, score in zip(items, scores):
            item.watch_score = max(0.0, min(1.0, float(score)))
        return RecommendResponse(user_id=user_id, items=items)

    # Transformer path
    model = _models.get("transformer")
    if model is None:
        raise HTTPException(status_code=503, detail="Transformer model not loaded.")

    with torch.no_grad():
        scores = model.predict({"sessions": [body.session]}).squeeze(0)

    top = scores.topk(body.k)
    items = [_video_row(int(vid)) for vid in top.indices.tolist()]
    for item, score in zip(items, top.values.tolist()):
        item.watch_score = max(0.0, min(1.0, float(score)))

    return RecommendResponse(user_id=user_id, items=items)
