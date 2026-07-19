import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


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


class DownloadError(Exception):
    pass


def download_audio(url: str, dest_dir: Path) -> dict:
    dest_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "yt-dlp",
        "-x", "--audio-format", "wav",
        "--write-info-json",
        "--output", str(dest_dir / "%(id)s.%(ext)s"),
        url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        reason = result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "unknown yt-dlp error"
        raise DownloadError(reason)

    info_files = list(dest_dir.glob("*.info.json"))
    if not info_files:
        raise DownloadError("yt-dlp reported success but no .info.json was found")
    meta = json.loads(info_files[0].read_text())

    audio_files = list(dest_dir.glob(f"{meta['id']}.wav"))
    if not audio_files:
        raise DownloadError("yt-dlp reported success but no .wav audio file was found")

    return {
        "audio_path": audio_files[0],
        "id": meta["id"],
        "title": meta.get("title", meta["id"]),
        "duration": str(meta.get("duration", "unknown")),
    }


def transcribe_audio(audio_path: Path):
    from faster_whisper import WhisperModel, BatchedInferencePipeline

    model = WhisperModel("large-v3-turbo", device="cuda", compute_type="int8_float16")
    batched = BatchedInferencePipeline(model=model)
    segments, _ = batched.transcribe(str(audio_path))
    return [{"start": seg.start, "text": seg.text} for seg in segments]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    args = parser.parse_args()

    tmp_dir = Path("/tmp/audio")
    output_dir = Path("/output/transcripts")
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        meta = download_audio(args.url, tmp_dir)
    except DownloadError as e:
        print(f"ERROR: failed to download audio: {e}", file=sys.stderr)
        sys.exit(1)

    segments = transcribe_audio(meta["audio_path"])

    info = {
        "source_url": args.url,
        "title": meta["title"],
        "duration": meta["duration"],
        "transcribed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }

    md = render_transcript_md(info, segments)
    out_path = output_dir / f"{meta['id']}.md"
    out_path.write_text(md)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
