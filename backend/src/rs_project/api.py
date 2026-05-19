"""FastAPI serving layer."""
from __future__ import annotations

import pickle
from contextlib import asynccontextmanager
from typing import Annotated

import torch
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from rs_project.config import settings

_models: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    for name in ("two_tower", "mtl_dcn", "transformer"):
        path = settings.artifacts_dir / f"{name}.pkl"
        if path.exists():
            with open(path, "rb") as f:
                _models[name] = pickle.load(f)
    yield
    _models.clear()


app = FastAPI(title="RS API", version="0.1.0", lifespan=lifespan)


class RecommendResponse(BaseModel):
    user_id: int
    recommended_video_ids: list[int]
    scores: list[float]


@app.get("/health")
def health():
    return {"status": "ok", "loaded_models": list(_models)}


@app.get("/recommend/{user_id}", response_model=RecommendResponse)
def recommend(
    user_id: int,
    k: Annotated[int, Query(ge=1, le=100)] = settings.top_k,
    model_name: str = "two_tower",
):
    model = _models.get(model_name)
    if model is None:
        raise HTTPException(status_code=503, detail=f"Model '{model_name}' not loaded.")

    with torch.no_grad():
        scores = model.predict([user_id]).squeeze(0)

    top = scores.topk(k)
    return RecommendResponse(
        user_id=user_id,
        recommended_video_ids=top.indices.tolist(),
        scores=top.values.tolist(),
    )
