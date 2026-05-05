from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Callable, Iterable
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd


YOUTUBE_API_BASE = "https://www.googleapis.com/youtube/v3"
CHANNEL_UPLOAD_MARKERS = {
    "",
    "nan",
    "na",
    "n/a",
    "none",
    "uploads",
    "channel videos",
    "channel uploads",
    "\u05e1\u05e8\u05d8\u05d5\u05e0\u05d9\u05dd \u05d1\u05e2\u05e8\u05d5\u05e5:",
}
PLAYLIST_ID_RE = re.compile(r"^(?!UC)[a-zA-Z0-9_-]{12,}$")


@dataclass(frozen=True)
class PlaylistSpec:
    topic: str
    channel_name: str
    channel_id: str
    playlist_name: str
    playlist_id: str | None
    max_videos: int
    entertainment_score: float
    playlist_description: str = ""
    source_kind: str = "playlist"


class YouTubeCatalogFetcher:
    """Fetch YouTube metadata and estimate catalog engagement features."""

    def __init__(
        self,
        api_key: str,
        seed: int = 42,
        transport: Callable[[str, dict], dict] | None = None,
    ):
        self.api_key = api_key
        self.rng = np.random.default_rng(seed)
        self.transport = transport or self._default_transport

    def fetch_playlists(
        self,
        specs: Iterable[PlaylistSpec],
        output_path: Path | None = None,
    ) -> pd.DataFrame:
        rows: list[dict] = []
        for spec in specs:
            rows.extend(self._fetch_spec(spec))
        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.drop_duplicates("video_id")
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(output_path, index=False)
        return df

    def _fetch_spec(self, spec: PlaylistSpec) -> list[dict]:
        playlist_id = spec.playlist_id
        source_kind = spec.source_kind
        if not playlist_id:
            playlist_id = self._uploads_playlist_id(spec.channel_id)
            source_kind = "channel_uploads"
        video_ids = self._playlist_video_ids(playlist_id, spec.max_videos)
        return self._fetch_video_rows(video_ids, spec, playlist_id, source_kind)

    def _uploads_playlist_id(self, channel_id: str) -> str:
        response = self.transport(
            "channels",
            {
                "part": "contentDetails",
                "id": channel_id,
                "maxResults": 1,
            },
        )
        items = response.get("items", [])
        if not items:
            raise ValueError(f"Could not resolve uploads playlist for channel_id={channel_id}")
        return items[0]["contentDetails"]["relatedPlaylists"]["uploads"]

    def _playlist_video_ids(self, playlist_id: str, max_videos: int) -> list[str]:
        video_ids: list[str] = []
        page_token = None
        while len(video_ids) < max_videos:
            params = {
                "part": "contentDetails",
                "playlistId": playlist_id,
                "maxResults": min(50, max_videos - len(video_ids)),
            }
            if page_token:
                params["pageToken"] = page_token
            response = self.transport("playlistItems", params)
            for item in response.get("items", []):
                video_id = item.get("contentDetails", {}).get("videoId")
                if video_id:
                    video_ids.append(video_id)
            page_token = response.get("nextPageToken")
            if not page_token:
                break
        return video_ids[:max_videos]

    def _fetch_video_rows(
        self,
        video_ids: list[str],
        spec: PlaylistSpec,
        source_id: str,
        source_kind: str,
    ) -> list[dict]:
        rows = []
        for start in range(0, len(video_ids), 50):
            batch = video_ids[start : start + 50]
            response = self.transport(
                "videos",
                {
                    "part": "snippet,contentDetails",
                    "id": ",".join(batch),
                    "maxResults": len(batch),
                },
            )
            for item in response.get("items", []):
                rows.append(self._row_from_video_resource(item, spec, source_id, source_kind))
        return rows

    def _row_from_video_resource(
        self,
        item: dict,
        spec: PlaylistSpec,
        source_id: str,
        source_kind: str,
    ) -> dict:
        video_id = item["id"]
        snippet = item.get("snippet", {})
        content_details = item.get("contentDetails", {})
        published = snippet.get("publishedAt") or datetime.now(timezone.utc).isoformat()
        publish_date = pd.to_datetime(published).date().isoformat()
        age_days = max(
            (datetime.now(timezone.utc).date() - pd.to_datetime(published).date()).days,
            0,
        )
        duration_sec = _parse_iso8601_duration(content_details.get("duration", "")) or int(
            self.rng.integers(120, 2400)
        )
        quality = float(self.rng.beta(4, 3))
        ctr = float(np.clip(self.rng.normal(0.055 + 0.045 * quality, 0.025), 0.02, 0.16))
        avd_fraction = float(np.clip(self.rng.normal(0.42 + 0.28 * quality, 0.12), 0.05, 0.95))
        view_count = int(np.exp(self.rng.normal(10.5, 1.6)) * np.exp(-age_days / 5000))
        description = _clean_description(snippet.get("description", ""))
        playlist_description = _clean_description(spec.playlist_description)
        return {
            "video_id": video_id,
            "channel_name": snippet.get("channelTitle") or spec.channel_name,
            "topic": spec.topic,
            "concepts": _concepts_from_text(f"{spec.playlist_name} {playlist_description}"),
            "title": snippet.get("title") or "Untitled video",
            "description": description if description else playlist_description,
            "duration_sec": duration_sec,
            "view_count": max(view_count, 100),
            "ctr": round(ctr, 4),
            "avd_sec": int(duration_sec * avd_fraction),
            "avd_fraction": round(avd_fraction, 3),
            "entertainment_score": round(float(np.clip(spec.entertainment_score, 0, 1)), 3),
            "publish_date": publish_date,
            "thumbnail_url": _best_thumbnail_url(snippet.get("thumbnails", {})),
            "source_kind": source_kind,
            "source_id": source_id,
            "source_name": spec.playlist_name or spec.channel_name,
            "source_channel_id": spec.channel_id,
            "source_channel_name": spec.channel_name,
        }

    def _default_transport(self, endpoint: str, params: dict) -> dict:
        query = urlencode({**params, "key": self.api_key})
        try:
            with urlopen(f"{YOUTUBE_API_BASE}/{endpoint}?{query}", timeout=30) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(_youtube_error_message(endpoint, exc.code, body)) from exc
        except URLError as exc:
            raise RuntimeError(f"YouTube API request failed for {endpoint}: {exc.reason}") from exc


def load_playlist_specs(path: Path) -> list[PlaylistSpec]:
    raw = _read_csv_with_fallback(path)
    if {"topic", "channel_name", "playlist_id"}.issubset(raw.columns):
        return _load_normalized_specs(raw)
    return _load_spreadsheet_specs(raw)


def _load_normalized_specs(raw: pd.DataFrame) -> list[PlaylistSpec]:
    df = raw.dropna(how="all").copy()
    if "max_videos" not in df.columns:
        df["max_videos"] = 30
    specs = []
    for row in df.to_dict("records"):
        topic = _clean_cell(row.get("topic"))
        playlist_id = _normalize_playlist_id(row.get("playlist_id"))
        channel_id = _clean_channel_id(row.get("channel_id"))
        if not topic or (not playlist_id and not channel_id):
            continue
        channel_name = _clean_cell(row.get("channel_name"))
        playlist_name = _clean_cell(row.get("playlist_name"))
        specs.append(
            PlaylistSpec(
                topic=topic,
                channel_name=channel_name or playlist_name,
                channel_id=channel_id,
                playlist_name=playlist_name or channel_name,
                playlist_id=playlist_id,
                max_videos=_cap_video_count(row.get("max_videos")),
                entertainment_score=_to_float(row.get("entertainment_score"), default=0.5),
                playlist_description=_clean_cell(row.get("playlist_description")),
                source_kind="playlist" if playlist_id else "channel_uploads",
            )
        )
    return specs


def _load_spreadsheet_specs(raw: pd.DataFrame) -> list[PlaylistSpec]:
    column_map = {
        "channel's topic": "topic",
        "channel's name": "channel_name",
        "channel's ID": "channel_id",
        "Playlist's name": "playlist_name",
        "entretainment score": "entertainment_score",
        "Max Amount": "max_videos",
        "Playlist ID": "playlist_id",
        "Playlist decreption": "playlist_description",
    }
    missing = set(column_map) - set(raw.columns)
    if missing:
        raise ValueError(f"Spreadsheet is missing columns: {sorted(missing)}")

    df = raw.rename(columns=column_map).dropna(how="all")
    specs = []
    for row in df.to_dict("records"):
        topic = _clean_cell(row.get("topic"))
        playlist_id = _normalize_playlist_id(row.get("playlist_id"))
        channel_id = _clean_channel_id(row.get("channel_id"))
        if not topic or (not playlist_id and not channel_id):
            continue
        channel_name = _clean_cell(row.get("channel_name"))
        playlist_name = _clean_cell(row.get("playlist_name"))
        specs.append(
            PlaylistSpec(
                topic=topic,
                channel_name=channel_name or playlist_name,
                channel_id=channel_id,
                playlist_name=playlist_name or channel_name,
                playlist_id=playlist_id,
                max_videos=_cap_video_count(row.get("max_videos")),
                entertainment_score=_to_float(row.get("entertainment_score"), default=0.5),
                playlist_description=_clean_cell(row.get("playlist_description")),
                source_kind="playlist" if playlist_id else "channel_uploads",
            )
        )
    return specs


def _normalize_playlist_id(raw: str | float | int | None) -> str | None:
    value = _clean_cell(raw)
    if _is_channel_upload_marker(value):
        return None

    parsed = urlparse(value)
    query = parsed.query or parsed.fragment
    if query:
        list_id = parse_qs(query).get("list", [None])[0]
        if list_id:
            value = list_id

    if "list=" in value:
        value = parse_qs(value.split("?", 1)[-1]).get("list", [value])[-1]

    value = value.strip()
    return value if PLAYLIST_ID_RE.match(value) else None


def _cap_video_count(raw: str | int | float | None, cap: int = 30) -> int:
    value = _clean_cell(raw)
    match = re.search(r"\d+", value)
    if not match:
        return cap
    return min(int(match.group()), cap)


def _clean_cell(value: str | float | int | None) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _clean_channel_id(value: str | float | int | None) -> str:
    cell = _clean_cell(value)
    return "" if cell.lower() in {"na", "nan", "n/a", "none"} else cell


def _is_channel_upload_marker(value: str) -> bool:
    lowered = value.strip().lower()
    return (
        lowered in CHANNEL_UPLOAD_MARKERS
        or "\u05e2\u05e8\u05d5\u05e5" in value
        or "channel" in lowered
    )


def _to_float(value: str | float | int | None, default: float) -> float:
    cell = _clean_cell(value)
    if not cell:
        return default
    try:
        return float(cell)
    except ValueError:
        return default


def _read_csv_with_fallback(path: Path) -> pd.DataFrame:
    last_error: UnicodeError | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1255"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeError as exc:
            last_error = exc
    if last_error:
        raise last_error
    return pd.read_csv(path)


def _clean_description(description: str, max_chars: int = 500) -> str:
    lines = []
    for line in str(description or "").splitlines():
        stripped = line.strip()
        if not stripped or "http://" in stripped or "https://" in stripped:
            continue
        lines.append(stripped)
    text = " ".join(lines)
    return text[:max_chars]


def _parse_iso8601_duration(raw: str) -> int | None:
    match = re.fullmatch(
        r"P(?:(?P<days>\d+)D)?T?(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)S)?",
        raw or "",
    )
    if not match:
        return None
    parts = {name: int(value or 0) for name, value in match.groupdict().items()}
    total = (
        parts["days"] * 86_400
        + parts["hours"] * 3_600
        + parts["minutes"] * 60
        + parts["seconds"]
    )
    return total or None


def _best_thumbnail_url(thumbnails: dict) -> str:
    for key in ["maxres", "standard", "high", "medium", "default"]:
        if key in thumbnails and thumbnails[key].get("url"):
            return thumbnails[key]["url"]
    return ""


def _concepts_from_text(text: str) -> str:
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9_+-]{2,}", text.lower())
    stop = {"the", "and", "with", "for", "videos", "playlist", "course", "series"}
    concepts = [token.replace("-", "_") for token in tokens if token not in stop]
    unique = []
    for token in concepts:
        if token not in unique:
            unique.append(token)
    return "|".join(unique[:3]) if unique else "none"


def _youtube_error_message(endpoint: str, status_code: int, body: str) -> str:
    try:
        payload = json.loads(body)
        error = payload.get("error", {})
        message = error.get("message", "")
        reason = ""
        details = error.get("errors", [])
        if details:
            reason = details[0].get("reason", "")
        suffix = f" ({reason})" if reason else ""
        return f"YouTube API {endpoint} request failed: HTTP {status_code}{suffix}: {message}"
    except json.JSONDecodeError:
        return f"YouTube API {endpoint} request failed: HTTP {status_code}"
