# RS Project

A Python-only YouTube-style recommendation system with a deliberately impressive demo path.

The model is **SOTA-inspired**, not a claim of production parity with YouTube. It uses the same broad shape:

1. **Retrieval**
   - BERT/SentenceTransformer item text embeddings when available locally, with TF-IDF + SVD fallback.
   - SASRec-style Transformer user tower over the last 10 watched videos.
   - FAISS-backed ANN retrieval when available.
   - Matrix factorization over implicit feedback blended with neural retrieval, popularity, and recency.

2. **Ranking**
   - Multi-task DCN ranker for click, like, and watch time.
   - Context features for time of day, weekend, pseudo-device, topic affinity, entertainment match, recency, popularity, concept overlap, and MF score.

3. **Demo layer**
   - FastAPI for recommendations.
   - React/Vite YouTube-style home page for exploring users and recommendations.
   - Streamlit fallback UI for quick Python-only inspection.
   - Synthetic data generator with causality guards, session intent, rewatches, negatives, and dynamic popularity.

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python scripts\run_pipeline.py --videos 800 --users 1200
python scripts\train_model.py
python scripts\evaluate_model.py
python scripts\serve_api.py
```

In another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open the React UI at `http://127.0.0.1:5173`.

## Data Files

Generated files live in `data/processed/`:

- `videos.csv`: training-facing observable video features.
- `videos_debug.csv`: generator internals for sanity checks only. Do not train on this.
- `users.csv`: synthetic user profiles and preference vectors.
- `interactions.csv`: watched videos, watch fraction, likes, logged negatives.

## Architecture

```text
src/rs_project/
  api/          FastAPI app and routes
  config/       settings
  domain/       Pydantic schemas
  ml/           two-stage recommender
  pipeline/     dataset generation and optional YouTube fetching
  services/     business logic
  repositories/ CSV-backed repositories
```

## YouTube API Note

The optional YouTube fetcher can populate a real catalog if you provide `YOUTUBE_API_KEY`.
Statistics are intentionally not required; the project estimates/synthesizes CTR, AVD, and popularity-like features so the demo remains usable without expensive API coverage.

## Model Contract

The PyTorch recommender intentionally trains only on serving-observable data:

- Video metadata/features: title, channel, topic, concepts, duration, view count, estimated CTR, estimated average-view-duration, entertainment score, publish date.
- User profile/features: topic preferences, entertainment preference, user type, watcher type, concept affinities.
- Interaction logs: watched video sequence, timestamp, watch fraction, like label, logged negative candidates.

It rejects generator/debug-only video columns such as `quality_score`, `pop_score`, `ctr_logit`, `recency_at_start`, and `age_days_at_start`.

Create a playlist spec CSV like `examples/youtube_playlists.example.csv`, then run:

```powershell
pip install -e ".[youtube]"
python scripts\fetch_youtube_catalog.py --spec examples\youtube_playlists.example.csv
python scripts\synthesize_interactions_for_videos.py --users 1200
python scripts\train_model.py
```

That real-catalog flow fetches YouTube metadata into `videos.csv`, estimates missing engagement-style catalog features, synthesizes user histories around the real catalog, then trains the same PyTorch recommender.

## Tests

```powershell
$env:PYTHONPATH="src"
pytest
```

The test model disables BERT and uses a tiny dataset so the smoke check stays quick. Normal training uses the local `sentence-transformers/all-MiniLM-L6-v2` model when it is available.
