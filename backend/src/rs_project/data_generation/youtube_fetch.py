"""Fetch YouTube metadata from datasets/raw/playlists.csv and rebuild demo data."""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from rs_project.config import settings
from rs_project.data_generation.interactions import generate_interactions
from rs_project.data_generation.users import generate_users

_API_BASE = "https://www.googleapis.com/youtube/v3"
_MAX_PER_PLAYLIST = 100
_ISO_RE = re.compile(r"PT(?:(?P<h>\d+)H)?(?:(?P<m>\d+)M)?(?:(?P<s>\d+)S)?")


def _get(endpoint: str, params: dict, api_key: str) -> dict:
    """
    Purpose: Call the YouTube Data API and return JSON payloads.
    Inputs: `endpoint: str`, `params: dict`, `api_key: str`.
    Outputs: `dict` value produced by the workflow.
    """
    params = {**params, "key": api_key}
    url = f"{_API_BASE}/{endpoint}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=20) as resp:
        return json.loads(resp.read().decode())


def _iso_to_sec(iso: str) -> int:
    """
    Purpose: Convert ISO-8601 duration text into seconds.
    Inputs: `iso: str`.
    Outputs: `int` value produced by the workflow.
    """
    m = _ISO_RE.match(iso or "")
    if not m:
        return 0
    return int(m.group("h") or 0) * 3600 + int(m.group("m") or 0) * 60 + int(m.group("s") or 0)


def _clean_playlist_id(raw: str) -> str | None:
    """
    Purpose: Normalize playlist identifiers from raw ids or URLs.
    Inputs: `raw: str`.
    Outputs: `str | None` value produced by the workflow.
    """
    if pd.isna(raw):
        return None
    raw = str(raw or "").strip()
    query = urllib.parse.urlparse(raw).query or raw
    raw = urllib.parse.parse_qs(query).get("list", [raw])[0].strip()
    if not raw or raw.upper() in ("N/A", "NA", "NAN"):
        return None
    return raw if re.fullmatch(r"[A-Za-z0-9_\-]+", raw) else None


def _parse_max(value: str) -> int:
    """
    Purpose: Parse the requested per-playlist fetch limit.
    Inputs: `value: str`.
    Outputs: `int` value produced by the workflow.
    """
    digits = re.sub(r"[^\d]", "", str(value or ""))
    return min(int(digits), _MAX_PER_PLAYLIST) if digits else 20


def _playlist_description(row: pd.Series) -> str:
    """
    Purpose: Fetch a playlist description from the YouTube API.
    Inputs: `row: pd.Series`.
    Outputs: `str` value produced by the workflow.
    """
    for column in ("Playlist description", "Playlist decreption"):
        value = row.get(column, "")
        if pd.notna(value) and str(value).strip():
            return str(value).strip()
    return ""


def fetch_playlist(playlist_id: str, api_key: str, max_videos: int) -> list[dict]:
    """
    Purpose: Fetch metadata rows for videos in one playlist.
    Inputs: `playlist_id: str`, `api_key: str`, `max_videos: int`.
    Outputs: `list[dict]` value produced by the workflow.
    """
    video_ids: list[str] = []
    page_token: str | None = None

    while len(video_ids) < max_videos:
        want = min(50, max_videos - len(video_ids))
        params: dict = {"part": "contentDetails", "playlistId": playlist_id, "maxResults": want}
        if page_token:
            params["pageToken"] = page_token
        data = _get("playlistItems", params, api_key)
        video_ids += [item["contentDetails"]["videoId"] for item in data.get("items", [])]
        page_token = data.get("nextPageToken")
        if not page_token:
            break

    if not video_ids:
        return []

    videos: list[dict] = []
    for i in range(0, len(video_ids), 50):
        batch = video_ids[i : i + 50]
        data = _get(
            "videos",
            {"part": "snippet,contentDetails,statistics", "id": ",".join(batch)},
            api_key,
        )
        for item in data.get("items", []):
            snip = item.get("snippet", {})
            stats = item.get("statistics", {})
            thumbs = snip.get("thumbnails", {})
            thumb_url = (
                thumbs.get("medium", {}).get("url")
                or thumbs.get("high", {}).get("url")
                or thumbs.get("default", {}).get("url")
                or ""
            )
            videos.append(
                {
                    "youtube_id": item["id"],
                    "title": snip.get("title", ""),
                    "description": snip.get("description", ""),
                    "channel_name": snip.get("channelTitle", ""),
                    "duration_sec": _iso_to_sec(item.get("contentDetails", {}).get("duration", "")),
                    "view_count": int(stats.get("viewCount", 0)),
                    "like_count": int(stats.get("likeCount", 0)),
                    "thumbnail_url": thumb_url,
                }
            )
    return videos


def fetch_all(
    api_key: str,
    raw_csv: Path,
    out_dir: Path,
    rng_seed: int = 42,
    num_users: int = 10_000,
    num_interactions: int = 500_000,
) -> pd.DataFrame:
    """
    Purpose: Fetch and combine metadata rows for all configured playlists.
    Inputs: `api_key: str`, `raw_csv: Path`, `out_dir: Path`, `rng_seed: int`, `num_users: int`, `num_interactions: int`.
    Outputs: `pd.DataFrame` value produced by the workflow.
    """
    playlists = pd.read_csv(raw_csv)
    rng = np.random.default_rng(rng_seed)
    all_rows: list[dict] = []

    for _, row in playlists.iterrows():
        pid = _clean_playlist_id(row.get("Playlist ID", ""))
        if not pid:
            pname = row.get("Playlist's name", "")
            cname = row.get("channel's name", "")
            print(f"  skip - no valid playlist ID for '{pname}' ({cname})")
            continue

        topic = str(row.get("channel's topic", "Unknown")).strip()
        entertainment = float(row.get("entretainment score") or 0.5)
        max_v = _parse_max(row.get("Max Amount", "20"))
        name = str(row.get("Playlist's name", pid))
        playlist_description = _playlist_description(row)

        print(f"  fetching '{name}' [{topic}] - up to {max_v} videos ...", end=" ", flush=True)
        try:
            videos = fetch_playlist(pid, api_key, max_v)
        except Exception as exc:
            print(f"ERROR: {exc}")
            continue

        print(f"{len(videos)} videos")
        for v in videos:
            v["topic"] = topic
            v["playlist_id"] = pid
            v["playlist_name"] = name
            v["playlist_description"] = playlist_description
            v["click_score"] = round(float(np.clip(rng.normal(entertainment, 0.10), 0.0, 1.0)), 4)
            v["watch_score"] = round(
                float(np.clip(rng.normal(entertainment * 0.85, 0.12), 0.0, 1.0)), 4
            )
            all_rows.append(v)

        time.sleep(0.15)

    if not all_rows:
        raise RuntimeError("No videos were fetched. Check your API key and network.")

    videos_df = (
        pd.DataFrame(all_rows)
        .drop_duplicates(subset=["youtube_id"], keep="first")
        .reset_index(drop=True)
    )
    videos_df.insert(0, "video_id", range(len(videos_df)))
    videos_df["upload_days_ago"] = rng.integers(0, 365 * 3, size=len(videos_df))
    videos_df["language"] = "en"
    out_dir.mkdir(parents=True, exist_ok=True)
    videos_df.to_csv(out_dir / "videos.csv", index=False)
    print(f"\nSaved {len(videos_df):,} videos  ->  {out_dir / 'videos.csv'}")

    users_df = generate_users(num_users, seed=rng_seed)
    users_df.to_csv(out_dir / "users.csv", index=False)
    print(f"Saved {len(users_df):,} users   ->  {out_dir / 'users.csv'}")

    ixn_df = generate_interactions(videos_df, users_df, num_interactions, seed=rng_seed)
    ixn_df.to_csv(out_dir / "interactions.csv", index=False)
    print(f"Saved {len(ixn_df):,} interactions  ->  {out_dir / 'interactions.csv'}")

    return videos_df


def main() -> None:
    """
    Purpose: Parse command-line arguments and run the module workflow.
    Inputs: None.
    Outputs: None; performs command-line side effects for the requested workflow.
    """
    api_key = settings.youtube_api_key
    if not api_key:
        raise SystemExit(
            "YOUTUBE_API_KEY is not set.\nAdd it to your .env file:  YOUTUBE_API_KEY=<your_key>"
        )

    raw_csv = settings.datasets_dir.parent / "raw" / "playlists.csv"
    if not raw_csv.exists():
        raise SystemExit(f"Raw playlists CSV not found: {raw_csv}")

    print(f"Fetching YouTube metadata from {raw_csv} ...\n")
    fetch_all(
        api_key=api_key,
        raw_csv=raw_csv,
        out_dir=settings.datasets_dir,
        rng_seed=settings.random_seed,
        num_users=settings.num_users,
        num_interactions=settings.num_interactions,
    )
    print("\nDone. Re-run training to use the new video data.")


if __name__ == "__main__":
    main()
