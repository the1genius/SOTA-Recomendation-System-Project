# RS Project — Video Recommender System

A full-stack recommender system for short-form video with synthetic data generation, multiple model architectures, offline evaluation, and a FastAPI serving layer.

## Structure

```
backend/           Python package: data, models, training, API
frontend/          Web interface
datasets/          Generated CSV data (git-ignored)
artifacts/         Trained model checkpoints (git-ignored)
```

## Quick start

```bash
cd backend
pip install -e ".[dev]"

# Generate synthetic data
python -m rs_project.data_generation

# Train
python -m rs_project.train --model two_tower

# Serve
uvicorn rs_project.api:app --reload
```

## Models

| Model | Task | File |
|-------|------|------|
| Two-Tower | Retrieval | `model/two_tower.py` |
| Transformer Session | Next-item | `model/transformer_session_aware.py` |
| MTL-DCN | Multi-task ranking | `model/mtl_dcn.py` |
| Consolidator | Retrieve+Rank / Ensemble | `model/consolidator.py` |
