# RS Project - Video Recommender System

A full-stack AI recommender system for short-form YouTube videos. The project builds a
video catalog and user interaction dataset, generates video content embeddings, trains
multiple recommender architectures, and serves Top-K recommendations through FastAPI and
a React/Vite frontend.

## Current Snapshot

- 10,000 synthetic users
- 1,258 YouTube videos
- 500,000 generated interactions
- About 57K viewing sessions
- Main topics: TECH, Chess, Fitness, Math-Science, Cooking

## Important Model Note

This project does **not** use BERT. Video text/content embeddings are generated with
Google Gemini Embedding 2 (`models/gemini-embedding-2`) when
`EMBEDDING_PROVIDER=gemini`. For local demos without an API key, the project also
includes a deterministic `local-semantic-hybrid-v1` embedding backend. The recommender
models consume these video embeddings; they are not BERT encoders.

## Repository Structure

```text
backend/                     Python package, training, models, API, data workflows
frontend/                    React/Vite web interface
datasets/raw/playlists.csv   Source playlist configuration for YouTube ingestion
datasets/processed/          Generated users, videos, interactions, and embeddings
artifacts/                   Trained model checkpoints and logs
```

## Quick Start

```bash
cd backend
pip install -e ".[dev]"
```

Copy `.env.example` to `.env` and fill in keys only for the workflows you need:

- `YOUTUBE_API_KEY` for YouTube playlist ingestion
- `GEMINI_API_KEY` for Google Gemini Embedding 2 embeddings
- `EMBEDDING_PROVIDER=gemini` to use Gemini instead of the local embedding backend

## Data And Embeddings

Generate a fully synthetic demo dataset:

```bash
python -m rs_project.data_generation
```

Fetch YouTube playlist metadata from `datasets/raw/playlists.csv` and rebuild the
processed dataset:

```bash
python -m rs_project.data_generation.youtube_fetch
```

Generate video content embeddings:

```bash
# Google Gemini Embedding 2
python -m rs_project.data_generation.embed_videos --provider gemini

# Local deterministic fallback
python -m rs_project.data_generation.embed_videos --provider local
```

Embedding outputs are written under `datasets/processed/` as `video_embeddings.npy`,
`video_embedding_ids.npy`, and `video_embedding_metadata.json`.

## Models

| Model | Role | Main Input | Training Objective |
| --- | --- | --- | --- |
| Two-Tower | Candidate retrieval | `user_id`, `video_id`, optional content embedding projection | BPR ranking loss |
| Transformer Session Encoder | Next-item prediction | Recent watched `video_id` sequence with positional encoding | Cross-entropy |
| MTL-DCN | Re-ranking and quality prediction | User/item features | CTR BCE, watch-fraction MSE, like BCE |
| Content-Based Retriever | Session/content fallback | Precomputed video embeddings and recent watch history | Cosine similarity |
| Hybrid Serving Ranker | Final API ranking | Model, content, profile, recency, and quality signals | Weighted blend |

Train individual models:

```bash
python -m rs_project.train --model two_tower
python -m rs_project.train --model transformer
python -m rs_project.train --model mtl_dcn
```

Trained models are saved to `artifacts/` and loaded automatically by the API when
available.

## API

Run the FastAPI backend:

```bash
cd backend
uvicorn rs_project.api:app --reload
```

Main endpoints:

```text
GET  /health
GET  /trending?k=60
GET  /users
GET  /users/{user_id}
GET  /recommend/{user_id}?model_name=hybrid&k=60
POST /recommend/session
```

If trained model artifacts are missing, the service falls back to content-based and
catalog-quality recommendations when embeddings/data are available.

## Frontend

```bash
cd frontend
npm install
npm run dev
```

The frontend expects the API at `http://127.0.0.1:8000` by default. Override it with
`VITE_API_BASE` if needed.
