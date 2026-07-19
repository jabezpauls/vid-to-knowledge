import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transcribe import format_timestamp, render_transcript_md


def test_format_timestamp_under_a_minute():
    assert format_timestamp(45) == "[00:45]"


def test_format_timestamp_over_a_minute():
    assert format_timestamp(75) == "[01:15]"


def test_render_transcript_md_includes_frontmatter_and_segments():
    info = {
        "source_url": "https://youtube.com/watch?v=abc123",
        "title": "Example Video",
        "duration": "1800",
        "transcribed_at": "2026-07-19T00:00:00Z",
    }
    segments = [
        {"start": 0.0, "text": " Hello there."},
        {"start": 65.0, "text": " Second segment."},
    ]

    result = render_transcript_md(info, segments)

    assert "source_url: https://youtube.com/watch?v=abc123" in result
    assert "title: Example Video" in result
    assert "[00:00] Hello there." in result
    assert "[01:05] Second segment." in result
