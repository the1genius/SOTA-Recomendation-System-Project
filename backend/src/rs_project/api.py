"""FastAPI serving layer."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from rs_project.serving import (
    DEFAULT_DEMO_K,
    HYBRID_MODEL_NAME,
    RecommendationService,
    RecommendResponse,
    SessionRecommendRequest,
    UserDetail,
)

service = RecommendationService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Purpose: Manage FastAPI startup and shutdown by loading and clearing service resources.
    Inputs: `app: FastAPI`.
    Outputs: The computed value used by the caller.
    """
    service.load()
    yield
    service.clear()


app = FastAPI(title="RS API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    """
    Purpose: Expose service readiness and loaded-model metadata.
    Inputs: None.
    Outputs: The computed value used by the caller.
    """
    return service.health()


@app.get("/trending", response_model=RecommendResponse)
def trending(k: Annotated[int, Query(ge=1, le=100)] = DEFAULT_DEMO_K):
    """
    Purpose: Return high-view-count videos for anonymous or fallback discovery.
    Inputs: `k: Annotated[int, Query(ge=1, le=100)]`.
    Outputs: The computed value used by the caller.
    """
    return service.trending(k)


@app.get("/users", response_model=dict)
def list_users(limit: int = 200):
    """
    Purpose: Return a compact list of available demo users.
    Inputs: `limit: int`.
    Outputs: The computed value used by the caller.
    """
    return service.list_users(limit)


@app.get("/users/{user_id}", response_model=UserDetail)
def get_user(user_id: int):
    """
    Purpose: Return one user profile with recent watch history.
    Inputs: `user_id: int`.
    Outputs: The computed value used by the caller.
    """
    return service.get_user(user_id)


@app.get("/recommend/{user_id}", response_model=RecommendResponse)
def recommend(
    user_id: int,
    k: Annotated[int, Query(ge=1, le=100)] = DEFAULT_DEMO_K,
    model_name: str = HYBRID_MODEL_NAME,
):
    """
    Purpose: Return model-backed recommendations for a specific user.
    Inputs: `user_id: int`, `k: Annotated[int, Query(ge=1, le=100)]`, `model_name: str`.
    Outputs: The computed value used by the caller.
    """
    return service.recommend(user_id, k, model_name)


@app.post("/recommend/session", response_model=RecommendResponse)
def recommend_session(body: SessionRecommendRequest, user_id: int = 0):
    """
    Purpose: Return recommendations conditioned on an explicit session history.
    Inputs: `body: SessionRecommendRequest`, `user_id: int`.
    Outputs: The computed value used by the caller.
    """
    return service.recommend_session(body, user_id)
