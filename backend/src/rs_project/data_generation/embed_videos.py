"""Generate local or Google video embeddings for videos.csv."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from rs_project.config import settings

_LOCAL_MODEL = "local-semantic-hybrid-v1"
_GEMINI_MODEL = "models/gemini-embedding-2"
_RETRY_DELAY = 5
_MAX_RETRIES = 4
_CHECKPOINT_EVERY = 25
_LOCAL_TEXT_DIM = 160
_LOCAL_HASH_DIM = 64
_RETRY_IN_RE = re.compile(r"(?:retry in|retryDelay['\"]?:\s*['\"]?)(\d+(?:\.\d+)?)s", re.IGNORECASE)
_DAILY_QUOTA_RE = re.compile(r"PerDay|per day|requests per day|limit:\s*1000", re.IGNORECASE)
_TEXT_VERSION = 3
_TEXT_FIELDS = [
    "title",
    "channel_name",
    "topic",
    "playlist_name",
    "playlist_description",
    "description",
]
_LOCAL_NUMERIC_FIELDS = [
    "view_count",
    "like_count",
    "click_score",
    "watch_score",
    "upload_days_ago",
    "duration_sec",
]


class DailyQuotaExceeded(RuntimeError):
    """
    Purpose: Signal that the embedding provider daily quota has been exhausted.
    Inputs: Constructor arguments documented on `__init__`, or subclass implementations.
    Outputs: Instances of `DailyQuotaExceeded` for use in video text embedding generation.
    """
    pass


class _RateLimiter:
    """
    Purpose: Throttle outbound embedding requests to a maximum request rate.
    Inputs: Constructor arguments documented on `__init__`, or subclass implementations.
    Outputs: Instances of `_RateLimiter` for use in video text embedding generation.
    """
    def __init__(self, requests_per_minute: int) -> None:
        """
        Purpose: Initialize `_RateLimiter` with its configuration and cached state.
        Inputs: Instance state plus `requests_per_minute: int`.
        Outputs: None; initializes instance attributes or test fixture state.
        """
        self.min_interval = 60.0 / max(requests_per_minute, 1)
        self.last_request_at = 0.0

    def wait(self) -> None:
        """
        Purpose: Implement `wait` behavior for video text embedding generation.
        Inputs: Instance or class state only; no external call arguments.
        Outputs: None; performs the described mutation, orchestration, or side effect.
        """
        now = time.monotonic()
        sleep_for = self.min_interval - (now - self.last_request_at)
        if sleep_for > 0:
            time.sleep(sleep_for)
        self.last_request_at = time.monotonic()


def _field(row: pd.Series, name: str) -> str:
    """
    Purpose: Read a string field from a video metadata row with a default.
    Inputs: `row: pd.Series`, `name: str`.
    Outputs: `str` value produced by the workflow.
    """
    value = row.get(name, "")
    if pd.isna(value) or str(value).strip() == "":
        return ""
    return str(value).strip()


def _make_text(row: pd.Series) -> str:
    """
    Purpose: Build the text prompt used for semantic video embeddings.
    Inputs: `row: pd.Series`.
    Outputs: `str` value produced by the workflow.
    """
    parts = [
        ("Title", _field(row, "title")),
        ("Channel", _field(row, "channel_name")),
        ("Topic", _field(row, "topic")),
        ("Playlist", _field(row, "playlist_name")),
        ("Playlist description", _field(row, "playlist_description")),
        ("Video description", _field(row, "description")),
    ]
    return "\n".join(f"{label}: {value}" for label, value in parts if value)


def _make_local_text(row: pd.Series) -> str:
    """
    Purpose: Accumulate text fragments for local TF-IDF embedding fallback.
    Inputs: `row: pd.Series`.
    Outputs: `str` value produced by the workflow.
    """
    pieces: list[str] = []

    def add(name: str, repeat: int, max_chars: int | None = None) -> None:
        """
        Purpose: Append a non-empty label and value fragment to local embedding text.
        Inputs: `name: str`, `repeat: int`, `max_chars: int | None`.
        Outputs: None; performs the described mutation, orchestration, or side effect.
        """
        value = _field(row, name)
        if not value:
            return
        if max_chars is not None:
            value = value[:max_chars]
        pieces.extend([f"{name.replace('_', ' ')} {value}"] * repeat)

    add("topic", 6)
    add("playlist_name", 5)
    add("title", 4)
    add("channel_name", 2)
    add("playlist_description", 2, max_chars=900)
    add("description", 1, max_chars=1_400)
    return "\n".join(pieces)


def _source_fingerprint(df: pd.DataFrame, provider: str) -> str:
    """
    Purpose: Hash source metadata so embedding caches can be invalidated safely.
    Inputs: `df: pd.DataFrame`, `provider: str`.
    Outputs: `str` value produced by the workflow.
    """
    fields = _TEXT_FIELDS + _LOCAL_NUMERIC_FIELDS + ["language"] if provider == "local" else _TEXT_FIELDS
    cols = ["video_id"] + [field for field in fields if field in df.columns]
    blob = df[cols].fillna("").astype(str).to_csv(index=False)
    return hashlib.sha256(f"{_TEXT_VERSION}\0{blob}".encode()).hexdigest()


def _metadata_payload(
    model: str,
    provider: str,
    df: pd.DataFrame,
) -> dict:
    """
    Purpose: Create the JSON-serializable embedding metadata payload.
    Inputs: `model: str`, `provider: str`, `df: pd.DataFrame`.
    Outputs: `dict` value produced by the workflow.
    """
    return {
        "text_version": _TEXT_VERSION,
        "provider": provider,
        "model": model,
        "num_videos": len(df),
        "source_sha256": _source_fingerprint(df, provider),
        "text_fields": _TEXT_FIELDS,
        "numeric_fields": _LOCAL_NUMERIC_FIELDS if provider == "local" else [],
    }


def _save_embeddings(emb_path, ids_path, meta_path, emb, ids, model, provider, df) -> None:
    """
    Purpose: Persist embedding arrays, ids, and sidecar metadata to disk.
    Inputs: `emb_path`, `ids_path`, `meta_path`, `emb`, `ids`, `model`, `provider`, `df`.
    Outputs: None; performs the described mutation, orchestration, or side effect.
    """
    np.save(emb_path, emb)
    np.save(ids_path, ids)
    meta_path.write_text(
        json.dumps(_metadata_payload(model, provider, df), indent=2) + "\n",
        encoding="utf-8",
    )


def _metadata_matches(
    path: Path,
    model: str,
    provider: str,
    df: pd.DataFrame,
) -> bool:
    """
    Purpose: Check whether existing embedding metadata matches current source data.
    Inputs: `path: Path`, `model: str`, `provider: str`, `df: pd.DataFrame`.
    Outputs: `bool` value produced by the workflow.
    """
    if not path.exists():
        return False
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return saved == _metadata_payload(model, provider, df)


def _safe_numeric(df: pd.DataFrame, name: str, default: float = 0.0) -> np.ndarray:
    """
    Purpose: Convert a dataframe series to numeric values with a fallback.
    Inputs: `df: pd.DataFrame`, `name: str`, `default: float`.
    Outputs: `np.ndarray` value produced by the workflow.
    """
    if name not in df.columns:
        return np.full(len(df), default, dtype=np.float32)
    return pd.to_numeric(df[name], errors="coerce").fillna(default).to_numpy(dtype=np.float32)


def _minmax(values: np.ndarray) -> np.ndarray:
    """
    Purpose: Scale numeric series into the zero-to-one range.
    Inputs: `values: np.ndarray`.
    Outputs: `np.ndarray` value produced by the workflow.
    """
    values = values.astype(np.float32)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros_like(values, dtype=np.float32)
    clean = values.copy()
    low = float(clean[finite].min())
    high = float(clean[finite].max())
    clean[~finite] = low
    if high - low <= 1e-8:
        return np.zeros_like(clean, dtype=np.float32)
    return ((clean - low) / (high - low)).astype(np.float32)


def _build_numeric_features(df: pd.DataFrame) -> np.ndarray:
    """
    Purpose: Create normalized numeric feature columns for local embeddings.
    Inputs: `df: pd.DataFrame`.
    Outputs: `np.ndarray` value produced by the workflow.
    """
    views = _minmax(np.log1p(_safe_numeric(df, "view_count")))
    likes = _minmax(np.log1p(_safe_numeric(df, "like_count")))
    click = np.clip(_safe_numeric(df, "click_score"), 0.0, 1.0)
    watch = np.clip(_safe_numeric(df, "watch_score"), 0.0, 1.0)
    duration = _minmax(np.log1p(np.maximum(_safe_numeric(df, "duration_sec", 120.0), 1.0)))
    age_days = np.maximum(_safe_numeric(df, "upload_days_ago", 365.0), 0.0)
    freshness = 1.0 / (1.0 + age_days / 365.0)
    quality = 0.34 * watch + 0.28 * click + 0.18 * views + 0.12 * likes + 0.08 * freshness
    return np.column_stack([views, likes, click, watch, duration, freshness, quality]).astype(
        np.float32
    )


def _build_categorical_features(df: pd.DataFrame) -> np.ndarray:
    """
    Purpose: Create one-hot categorical features for local embeddings.
    Inputs: `df: pd.DataFrame`.
    Outputs: `np.ndarray` value produced by the workflow.
    """
    weighted_fields = [
        ("topic", 6),
        ("playlist_name", 5),
        ("channel_name", 3),
        ("language", 1),
    ]
    rows: list[list[str]] = []
    for _, row in df.iterrows():
        tokens: list[str] = []
        for field, repeat in weighted_fields:
            value = _field(row, field).lower()
            if value:
                tokens.extend([f"{field}={value}"] * repeat)
        rows.append(tokens or ["unknown"])
    hasher = FeatureHasher(n_features=_LOCAL_HASH_DIM, input_type="string", alternate_sign=False)
    hashed = hasher.transform(rows).toarray().astype(np.float32)
    return normalize(hashed, norm="l2", copy=False)


def _fit_local_embeddings(df: pd.DataFrame) -> np.ndarray:
    """
    Purpose: Build local embeddings from text, categorical, and numeric signals.
    Inputs: `df: pd.DataFrame`.
    Outputs: `np.ndarray` value produced by the workflow.
    """
    local_texts = [_make_local_text(row) for _, row in df.iterrows()]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        stop_words="english",
        ngram_range=(1, 2),
        max_features=max(256, min(8_192, len(local_texts) * 24)),
        sublinear_tf=True,
        token_pattern=r"(?u)\b[\w#][\w#+.-]{1,}\b",
    )
    tfidf = vectorizer.fit_transform(local_texts)

    n_components = min(_LOCAL_TEXT_DIM, max(1, tfidf.shape[0] - 1), max(1, tfidf.shape[1] - 1))
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    semantic = normalize(svd.fit_transform(tfidf).astype(np.float32), norm="l2", copy=False)
    if semantic.shape[1] < _LOCAL_TEXT_DIM:
        semantic = np.hstack(
            [semantic, np.zeros((semantic.shape[0], _LOCAL_TEXT_DIM - semantic.shape[1]), dtype=np.float32)]
        )

    categorical = _build_categorical_features(df)
    numeric = _build_numeric_features(df)
    combined = np.hstack([1.35 * semantic, 0.75 * categorical, 0.35 * numeric]).astype(np.float32)
    return normalize(combined, norm="l2", copy=False).astype(np.float32)


def _retry_delay(exc: Exception) -> float | None:
    """
    Purpose: Compute exponential retry delay with jitter.
    Inputs: `exc: Exception`.
    Outputs: `float | None` value produced by the workflow.
    """
    matches = [float(match) for match in _RETRY_IN_RE.findall(str(exc))]
    return max(matches) + 2.0 if matches else None


def _is_daily_quota_error(exc: Exception) -> bool:
    """
    Purpose: Detect Gemini daily quota failures from an exception.
    Inputs: `exc: Exception`.
    Outputs: `bool` value produced by the workflow.
    """
    return bool(_DAILY_QUOTA_RE.search(str(exc)))


def _embed_one(text: str, model: str, client, limiter: _RateLimiter) -> list[float]:
    """
    Purpose: Embed a single text document with retry handling.
    Inputs: `text: str`, `model: str`, `client`, `limiter: _RateLimiter`.
    Outputs: `list[float]` value produced by the workflow.
    """
    for attempt in range(_MAX_RETRIES):
        try:
            limiter.wait()
            result = client.models.embed_content(
                model=model,
                contents=[text],
                config={"task_type": "RETRIEVAL_DOCUMENT"},
            )
        except Exception as exc:
            if _is_daily_quota_error(exc):
                raise DailyQuotaExceeded(str(exc)) from exc
            if attempt == _MAX_RETRIES - 1:
                raise
            wait = _retry_delay(exc) or _RETRY_DELAY * (2**attempt)
            print(f"    retry {attempt + 1}/{_MAX_RETRIES} after {wait}s - {exc}")
            time.sleep(wait)
        else:
            return result.embeddings[0].values
    raise RuntimeError("unreachable")


def _embed_with_gemini(
    texts: list[str],
    vid_ids: np.ndarray,
    out_dir: Path,
    api_key: str,
    model: str,
    force: bool,
    df: pd.DataFrame,
) -> np.ndarray:
    """
    Purpose: Embed all video texts through Gemini and save partial progress.
    Inputs: `texts: list[str]`, `vid_ids: np.ndarray`, `out_dir: Path`, `api_key: str`, `model: str`, `force: bool`, `df: pd.DataFrame`.
    Outputs: `np.ndarray` value produced by the workflow.
    """
    out_emb = out_dir / "video_embeddings.npy"
    out_ids = out_dir / "video_embedding_ids.npy"
    out_meta = out_dir / "video_embedding_metadata.json"
    partial_emb = out_dir / "video_embeddings.gemini.partial.npy"
    partial_ids = out_dir / "video_embedding_ids.gemini.partial.npy"
    partial_meta = out_dir / "video_embeddings.gemini.partial.json"
    n = len(texts)
    all_embeddings: list[list[float]] = []
    start_idx = 0

    if partial_emb.exists() and partial_ids.exists() and not force:
        emb = np.load(partial_emb)
        ids = np.load(partial_ids)
        partial_vid_ids = vid_ids[: len(ids)]
        partial_df = df.iloc[: len(ids)].copy()
        if (
            len(emb) == len(ids)
            and len(ids) < n
            and np.array_equal(ids, partial_vid_ids)
            and _metadata_matches(partial_meta, model, "gemini", partial_df)
        ):
            all_embeddings = emb.astype(np.float32).tolist()
            start_idx = len(ids)
            print(f"Resuming from partial embeddings: {start_idx}/{n} already embedded.")
    from google import genai

    client = genai.Client(api_key=api_key)
    rpm = settings.gemini_embed_rpm
    limiter = _RateLimiter(rpm)

    print(f"Embedding {n} videos with {model} at up to {rpm} requests/min ...")

    def save_partial() -> None:
        """
        Purpose: Persist the successful prefix of Gemini embeddings during long runs.
        Inputs: None.
        Outputs: None; performs the described mutation, orchestration, or side effect.
        """
        if not all_embeddings:
            return
        partial_arr = np.array(all_embeddings, dtype=np.float32)
        current_df = df.iloc[: len(all_embeddings)].copy()
        _save_embeddings(
            partial_emb,
            partial_ids,
            partial_meta,
            partial_arr,
            vid_ids[: len(all_embeddings)],
            model,
            "gemini",
            current_df,
        )

    try:
        for idx in range(start_idx, n):
            all_embeddings.append(_embed_one(texts[idx], model, client, limiter))
            done = idx + 1
            if done % _CHECKPOINT_EVERY == 0:
                save_partial()
            if done % 10 == 0 or done == n:
                print(f"  {done}/{n}", end="\r", flush=True)
        save_partial()
    except DailyQuotaExceeded:
        save_partial()
        print(
            "\nGemini daily embedding quota is exhausted. "
            f"Saved partial progress: {len(all_embeddings)}/{n}. "
            "Rerun this command after the quota resets to resume."
        )
        return np.array(all_embeddings, dtype=np.float32)

    emb_arr = np.array(all_embeddings, dtype=np.float32)
    _save_embeddings(out_emb, out_ids, out_meta, emb_arr, vid_ids, model, "gemini", df)
    partial_emb.unlink(missing_ok=True)
    partial_ids.unlink(missing_ok=True)
    partial_meta.unlink(missing_ok=True)
    print(f"\nDone - {len(all_embeddings)} embeddings, dim={len(all_embeddings[0])}")
    print(f"Saved  {out_emb}  shape={emb_arr.shape}")
    print(f"Saved  {out_ids}")
    print(f"Saved  {out_meta}")
    return emb_arr


def embed_videos(
    videos_csv: Path,
    out_dir: Path,
    api_key: str = "",
    model: str = _LOCAL_MODEL,
    force: bool = False,
    provider: str = "local",
) -> np.ndarray:
    """
    Purpose: Create or reuse video embedding files for the processed catalog.
    Inputs: `videos_csv: Path`, `out_dir: Path`, `api_key: str`, `model: str`, `force: bool`, `provider: str`.
    Outputs: `np.ndarray` value produced by the workflow.
    """
    out_emb = out_dir / "video_embeddings.npy"
    out_ids = out_dir / "video_embedding_ids.npy"
    out_meta = out_dir / "video_embedding_metadata.json"
    out_dir.mkdir(parents=True, exist_ok=True)

    provider = provider.lower().strip()
    if provider not in {"local", "gemini"}:
        raise ValueError("provider must be either 'local' or 'gemini'.")

    df = pd.read_csv(videos_csv)
    if "video_id" not in df.columns:
        raise ValueError("videos.csv must include a video_id column.")
    if "youtube_id" in df.columns and "playlist_description" not in df.columns:
        raise ValueError("YouTube videos.csv files must include a playlist_description column.")

    vid_ids = df["video_id"].values.astype(np.int64)
    n = len(df)

    if out_emb.exists() and out_ids.exists() and not force:
        emb = np.load(out_emb)
        ids = np.load(out_ids)
        if (
            len(emb) == len(ids) == n
            and np.array_equal(ids, vid_ids)
            and _metadata_matches(out_meta, model, provider, df)
        ):
            print(f"Embeddings already exist at {out_emb}  (pass force=True to re-embed)")
            return emb.astype(np.float32)
        print("Existing embeddings are stale; re-embedding.")

    if provider == "local":
        print(f"Building {n} local semantic-hybrid video embeddings ...")
        emb_arr = _fit_local_embeddings(df)
        _save_embeddings(out_emb, out_ids, out_meta, emb_arr, vid_ids, model, provider, df)
        print(f"Saved  {out_emb}  shape={emb_arr.shape}")
        print(f"Saved  {out_ids}")
        print(f"Saved  {out_meta}")
        return emb_arr

    if not api_key:
        raise ValueError("GEMINI_API_KEY is required when provider='gemini'.")
    texts = [_make_text(row) for _, row in df.iterrows()]
    return _embed_with_gemini(texts, vid_ids, out_dir, api_key, model, force, df)


def main() -> None:
    """
    Purpose: Parse command-line arguments and run the module workflow.
    Inputs: None.
    Outputs: None; performs command-line side effects for the requested workflow.
    """
    parser = argparse.ArgumentParser(description="Generate text embeddings for videos.csv.")
    parser.add_argument("--force", action="store_true", help="Re-embed all videos from scratch.")
    parser.add_argument(
        "--provider",
        choices=["local", "gemini"],
        default=settings.embedding_provider,
        help="Embedding backend. The local backend is deterministic and needs no API key.",
    )
    parser.add_argument("--model", default=None, help="Override the embedding model name.")
    args = parser.parse_args()

    provider = args.provider
    if provider == "gemini":
        api_key = settings.gemini_api_key
        if not api_key:
            raise SystemExit(
                "GEMINI_API_KEY is not set.\n"
                "Either add it to your .env file or use the default local provider."
            )
        model = args.model or settings.gemini_embed_model
    else:
        api_key = ""
        model = args.model or settings.local_embed_model

    csv = settings.datasets_dir / "videos.csv"
    out_dir = settings.datasets_dir

    if not csv.exists():
        raise SystemExit(f"videos.csv not found: {csv}")

    embed_videos(csv, out_dir, api_key=api_key, model=model, force=args.force, provider=provider)


if __name__ == "__main__":
    main()
