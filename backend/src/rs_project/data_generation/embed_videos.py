"""Generate Gemini text embeddings for every video in videos.csv.

Saves:
  datasets/processed/video_embeddings.npy   float32  (num_videos, embed_dim)
  datasets/processed/video_embedding_ids.npy int64    (num_videos,)  — video_id per row

Usage:
    cd backend
    python -m rs_project.data_generation.embed_videos

Requires GEMINI_API_KEY in .env (get one at https://aistudio.google.com).
Model default: models/text-embedding-004 (768 dims, stable).
Override with GEMINI_EMBED_MODEL env var, e.g.:
    GEMINI_EMBED_MODEL=models/gemini-embedding-exp-03-07
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from rs_project.config import settings

_DEFAULT_MODEL = "models/text-embedding-004"
_BATCH_SIZE    = 100   # Gemini API max per request
_RETRY_DELAY   = 5     # seconds between retries on rate-limit / server errors
_MAX_RETRIES   = 4


def _make_text(row: pd.Series) -> str:
    """Single canonical text representation for a video row."""
    parts = [
        str(row.get("title", "") or ""),
        str(row.get("channel_name", "") or ""),
        str(row.get("topic", "") or ""),
        str(row.get("description", "") or ""),
    ]
    return " | ".join(p.strip() for p in parts if p.strip())


def _embed_batch(texts: list[str], model: str, client) -> list[list[float]]:
    """Call the Gemini embedding API for one batch, with retries."""
    for attempt in range(_MAX_RETRIES):
        try:
            result = client.models.embed_content(
                model=model,
                contents=texts,
                config={"task_type": "RETRIEVAL_DOCUMENT"},
            )
            return [e.values for e in result.embeddings]
        except Exception as exc:
            if attempt == _MAX_RETRIES - 1:
                raise
            wait = _RETRY_DELAY * (2 ** attempt)
            print(f"    retry {attempt + 1}/{_MAX_RETRIES} after {wait}s — {exc}")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def embed_videos(
    videos_csv: Path,
    out_dir: Path,
    api_key: str,
    model: str = _DEFAULT_MODEL,
    force: bool = False,
) -> np.ndarray:
    out_emb = out_dir / "video_embeddings.npy"
    out_ids = out_dir / "video_embedding_ids.npy"

    if out_emb.exists() and not force:
        print(f"Embeddings already exist at {out_emb}  (pass force=True to re-embed)")
        return np.load(out_emb)

    from google import genai  # imported here so the rest of the project doesn't need it

    client = genai.Client(api_key=api_key)

    df = pd.read_csv(videos_csv)
    texts    = [_make_text(row) for _, row in df.iterrows()]
    vid_ids  = df["video_id"].values.astype(np.int64)
    n        = len(texts)

    print(f"Embedding {n} videos with {model} …")
    all_embeddings: list[list[float]] = []

    for start in range(0, n, _BATCH_SIZE):
        end   = min(start + _BATCH_SIZE, n)
        batch = texts[start:end]
        vecs  = _embed_batch(batch, model, client)
        all_embeddings.extend(vecs)
        print(f"  {end}/{n}", end="\r", flush=True)
        time.sleep(0.1)  # gentle rate limiting

    print(f"\nDone — {len(all_embeddings)} embeddings, dim={len(all_embeddings[0])}")

    emb_arr = np.array(all_embeddings, dtype=np.float32)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_emb, emb_arr)
    np.save(out_ids, vid_ids)
    print(f"Saved  {out_emb}  shape={emb_arr.shape}")
    print(f"Saved  {out_ids}")
    return emb_arr


def main() -> None:
    api_key = settings.gemini_api_key
    if not api_key:
        raise SystemExit(
            "GEMINI_API_KEY is not set.\n"
            "Add it to your .env file:  GEMINI_API_KEY=<your_key>\n"
            "Get one free at https://aistudio.google.com"
        )

    model   = getattr(settings, "gemini_embed_model", _DEFAULT_MODEL)
    csv     = settings.datasets_dir / "videos.csv"
    out_dir = settings.datasets_dir

    if not csv.exists():
        raise SystemExit(f"videos.csv not found: {csv}")

    embed_videos(csv, out_dir, api_key, model)


if __name__ == "__main__":
    main()
