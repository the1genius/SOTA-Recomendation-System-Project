from rs_project.pipeline.steps.fetch_youtube import (
    PlaylistSpec,
    YouTubeCatalogFetcher,
    _load_spreadsheet_specs,
    _parse_iso8601_duration,
)


def test_parse_iso8601_duration():
    assert _parse_iso8601_duration("PT1H2M3S") == 3723
    assert _parse_iso8601_duration("PT15M") == 900
    assert _parse_iso8601_duration("PT45S") == 45
    assert _parse_iso8601_duration("") is None


def test_spreadsheet_parser_handles_real_sheet_edge_cases():
    import pandas as pd

    raw = pd.DataFrame(
        [
            {},
            {
                "channel's topic": "Chess",
                "channel's name": "Chess Channel",
                "channel's ID": "UC1234567890123456789012",
                "Playlist's name": "Openings",
                "entretainment score": 0.7,
                "Max Amount": "100+",
                "Playlist ID": "https://www.youtube.com/playlist?list=PLabcdefghijk123456",
                "Playlist decreption": "desc",
            },
            {
                "channel's topic": "Cooking",
                "channel's name": "Croissant",
                "channel's ID": "UC9999999999999999999999",
                "Playlist's name": "Uploads",
                "entretainment score": 0.9,
                "Max Amount": "22",
                "Playlist ID": "\u05e1\u05e8\u05d8\u05d5\u05e0\u05d9\u05dd \u05d1\u05e2\u05e8\u05d5\u05e5:",
                "Playlist decreption": "desc",
            },
            {
                "channel's topic": "TECH",
                "channel's name": "N/A",
                "channel's ID": "NA",
                "Playlist's name": "BBC Science",
                "entretainment score": 0.4,
                "Max Amount": "50",
                "Playlist ID": "PLzzzzzzzzzzzzzzzz",
                "Playlist decreption": "desc",
            },
            {
                "channel's topic": "Fitness",
                "channel's name": "Browney",
                "channel's ID": "UC5555555555555555555555",
                "Playlist's name": "Workout",
                "entretainment score": 0.8,
                "Max Amount": "30",
                "Playlist ID": "P7tblIUXZs0&list=PLw-mT1z2U6pLPL1hwNnf76XyOkDSD8FNI",
                "Playlist decreption": "desc",
            },
        ]
    )

    specs = _load_spreadsheet_specs(raw)

    assert len(specs) == 4
    assert specs[0].max_videos == 30
    assert specs[0].playlist_id == "PLabcdefghijk123456"
    assert specs[1].source_kind == "channel_uploads"
    assert specs[1].max_videos == 22
    assert specs[2].channel_id == ""
    assert specs[2].playlist_id == "PLzzzzzzzzzzzzzzzz"
    assert specs[3].playlist_id == "PLw-mT1z2U6pLPL1hwNnf76XyOkDSD8FNI"


def test_youtube_fetcher_supports_playlist_and_channel_uploads():
    calls = []

    def transport(endpoint: str, params: dict) -> dict:
        calls.append((endpoint, params))
        if endpoint == "channels":
            return {
                "items": [
                    {"contentDetails": {"relatedPlaylists": {"uploads": "UUuploads123456789"}}}
                ]
            }
        if endpoint == "playlistItems":
            prefix = "upload" if params["playlistId"].startswith("UU") else "playlist"
            return {
                "items": [
                    {"contentDetails": {"videoId": f"{prefix}_a"}},
                    {"contentDetails": {"videoId": f"{prefix}_b"}},
                ]
            }
        if endpoint == "videos":
            return {
                "items": [
                    {
                        "id": video_id,
                        "snippet": {
                            "title": f"Title {video_id}",
                            "channelTitle": "Fetched Channel",
                            "publishedAt": "2024-01-02T00:00:00Z",
                            "description": "Useful description\nhttps://example.com",
                            "thumbnails": {"high": {"url": "https://img.example/high.jpg"}},
                        },
                        "contentDetails": {"duration": "PT10M"},
                    }
                    for video_id in params["id"].split(",")
                ]
            }
        raise AssertionError(endpoint)

    specs = [
        PlaylistSpec("Chess", "A", "UCa", "P", "PLplaylist123456", 2, 0.6),
        PlaylistSpec("Cooking", "B", "UCb", "Uploads", None, 2, 0.9, source_kind="channel_uploads"),
    ]
    df = YouTubeCatalogFetcher("test-key", transport=transport).fetch_playlists(specs)

    assert len(df) == 4
    assert set(df["source_kind"]) == {"playlist", "channel_uploads"}
    assert df.iloc[0]["duration_sec"] == 600
    assert df.iloc[0]["description"] == "Useful description"
    assert any(call[0] == "channels" for call in calls)
