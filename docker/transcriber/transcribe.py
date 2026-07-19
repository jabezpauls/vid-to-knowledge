def format_timestamp(seconds: float) -> str:
    total_seconds = int(seconds)
    minutes, secs = divmod(total_seconds, 60)
    return f"[{minutes:02d}:{secs:02d}]"


def render_transcript_md(info: dict, segments: list) -> str:
    frontmatter = (
        "---\n"
        f"source_url: {info['source_url']}\n"
        f"title: {info['title']}\n"
        f"duration_seconds: {info['duration']}\n"
        f"transcribed_at: {info['transcribed_at']}\n"
        "---\n\n"
    )
    body_lines = [
        f"{format_timestamp(seg['start'])} {seg['text'].strip()}"
        for seg in segments
    ]
    return frontmatter + "\n".join(body_lines) + "\n"
