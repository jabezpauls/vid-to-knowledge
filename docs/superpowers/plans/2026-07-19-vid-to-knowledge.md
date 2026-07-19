# vid-to-knowledge Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local, GPU-accelerated Docker pipeline that transcribes a YouTube video (yt-dlp + faster-whisper) and a Claude skill that turns the transcript into a structured knowledge Markdown file.

**Architecture:** A one-shot Docker Compose service (`transcriber`) downloads audio via yt-dlp and transcribes it with faster-whisper on GPU, writing a timestamped transcript to a mounted `./output/transcripts/` volume. A separate Claude skill (`.claude/skills/vid-to-knowledge/SKILL.md`) instructs the invoking agent (Sonnet) to run that container, read the transcript, and synthesize a knowledge doc into `./output/knowledge/`. No LLM API keys ever enter the container.

**Tech Stack:** Docker Compose, `nvidia/cuda:12.3.2-cudnn9-runtime-ubuntu22.04` base image, Python 3, `yt-dlp`, `faster-whisper` (CTranslate2), `pytest` for pure-function unit tests.

## Global Constraints

- Base image pinned to `nvidia/cuda:12.3.2-cudnn9-runtime-ubuntu22.04` (CTranslate2 requires CUDA 12 + cuDNN 9; cuDNN-8 images fail at runtime).
- GPU reservation in compose must include `capabilities: [gpu]` explicitly, or `docker compose run` errors even with the `nvidia` runtime registered.
- `yt-dlp` is installed unpinned (always latest) — YouTube extractors break monthly.
- Model cache (`/root/.cache/huggingface`, i.e. `HF_HOME`) must be a named volume, or `large-v3-turbo` (~1.5GB) re-downloads on every `--rm` run.
- Whisper model: `large-v3-turbo`, `compute_type="int8_float16"`, GPU device, via `BatchedInferencePipeline`.
- No `--language` flag — auto-detect.
- Transcript retains segment-level `[MM:SS]` timestamps.
- No speaker diarization, no caption-fetch shortcut, no HTTP API, no batch queuing (out of scope per spec).
- No LLM API keys or calls inside the Docker container.
- Invocation: `docker compose run --rm transcriber "<youtube-url>"`.

---

## File Structure

- `docker-compose.yml` — the one service, GPU reservation, volumes.
- `docker/transcriber/Dockerfile` — pinned base image, system deps, pip deps.
- `docker/transcriber/transcribe.py` — entrypoint script: download, transcribe, render, write.
- `docker/transcriber/tests/test_transcribe.py` — pytest for the pure-function pieces (timestamp formatting, Markdown rendering) — no GPU/network needed.
- `.claude/skills/vid-to-knowledge/SKILL.md` — agent-facing instructions.
- `.gitignore` — excludes `output/`.
- `output/transcripts/.gitkeep`, `output/knowledge/.gitkeep` — keep empty dirs in git.

---

### Task 1: Project scaffolding

**Files:**
- Create: `.gitignore`
- Create: `output/transcripts/.gitkeep`
- Create: `output/knowledge/.gitkeep`

**Interfaces:**
- Produces: `./output/transcripts/` and `./output/knowledge/` directories that Task 5 and the skill (Task 6) write into and read from.

- [ ] **Step 1: Create `.gitignore`**

```
output/*
!output/transcripts/.gitkeep
!output/knowledge/.gitkeep
```

- [ ] **Step 2: Create the output directory placeholders**

```bash
mkdir -p output/transcripts output/knowledge
touch output/transcripts/.gitkeep output/knowledge/.gitkeep
```

- [ ] **Step 3: Verify structure**

Run: `find output -type f`
Expected:
```
output/transcripts/.gitkeep
output/knowledge/.gitkeep
```

- [ ] **Step 4: Commit**

```bash
git add .gitignore output/transcripts/.gitkeep output/knowledge/.gitkeep
git commit -m "Scaffold output directories and gitignore"
```

---

### Task 2: Dockerfile for the transcriber image

**Files:**
- Create: `docker/transcriber/Dockerfile`
- Create: `docker/transcriber/requirements.txt`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces: a buildable image tagged `vid-to-knowledge-transcriber` with `python3`, `ffmpeg`, `yt-dlp`, `faster-whisper` installed, GPU-visible via `nvidia-smi`. Task 3 (compose file) references this Dockerfile via `build:`.

- [ ] **Step 1: Write `docker/transcriber/requirements.txt`**

```
faster-whisper
yt-dlp
```

(Both unpinned — `yt-dlp` per Global Constraints; `faster-whisper` because we want the CTranslate2 build matching whatever CUDA/cuDNN combo is in the pinned base image, and pinning it separately risks a version skew we'd have to chase manually.)

- [ ] **Step 2: Write `docker/transcriber/Dockerfile`**

```dockerfile
FROM nvidia/cuda:12.3.2-cudnn9-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

COPY transcribe.py .

ENV HF_HOME=/root/.cache/huggingface

ENTRYPOINT ["python3", "transcribe.py"]
```

- [ ] **Step 3: Build the image directly (without compose) to isolate build errors**

Run: `docker build -t vid-to-knowledge-transcriber -f docker/transcriber/Dockerfile docker/transcriber`
Expected: build completes with `Successfully tagged vid-to-knowledge-transcriber:latest` (this will fail at the `COPY transcribe.py .` step since that file doesn't exist yet — that's expected; create an empty placeholder to unblock the build check)

- [ ] **Step 4: Create a temporary placeholder so the build can be verified**

```bash
touch docker/transcriber/transcribe.py
```

Re-run: `docker build -t vid-to-knowledge-transcriber -f docker/transcriber/Dockerfile docker/transcriber`
Expected: `Successfully tagged vid-to-knowledge-transcriber:latest`

- [ ] **Step 5: Verify GPU visibility inside the built image**

Run: `docker run --rm --gpus all --entrypoint nvidia-smi vid-to-knowledge-transcriber`
Expected: a table showing the RTX 4070 Laptop GPU (confirms the base image + driver + `--gpus all` wiring works before compose is involved).

- [ ] **Step 6: Commit**

```bash
git add docker/transcriber/Dockerfile docker/transcriber/requirements.txt docker/transcriber/transcribe.py
git commit -m "Add transcriber Dockerfile with GPU-verified base image"
```

---

### Task 3: docker-compose.yml

**Files:**
- Create: `docker-compose.yml`

**Interfaces:**
- Consumes: `docker/transcriber/Dockerfile` (Task 2) via `build:`.
- Produces: the `transcriber` service name and `./output` bind mount, which Task 5's `transcribe.py` writes into (as `/output` inside the container) and which the skill (Task 6) reads from on the host.

- [ ] **Step 1: Write `docker-compose.yml`**

```yaml
services:
  transcriber:
    build:
      context: ./docker/transcriber
      dockerfile: Dockerfile
    image: vid-to-knowledge-transcriber
    volumes:
      - ./output:/output
      - hf-cache:/root/.cache/huggingface
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]

volumes:
  hf-cache:
```

- [ ] **Step 2: Sanity-check GPU passthrough through compose itself**

Run: `docker compose run --rm --entrypoint nvidia-smi transcriber`
Expected: the GPU table again, this time proving `docker compose run` (not just `docker run`) honors the `deploy.resources.reservations.devices` block.

- [ ] **Step 3: Commit**

```bash
git add docker-compose.yml
git commit -m "Add docker-compose.yml with GPU reservation and HF cache volume"
```

---

### Task 4: Pure-function unit tests for transcript rendering

**Files:**
- Create: `docker/transcriber/tests/test_transcribe.py`
- Modify: `docker/transcriber/transcribe.py`

**Interfaces:**
- Produces: `format_timestamp(seconds: float) -> str` and `render_transcript_md(info: dict, segments: list[dict]) -> str`, both used by `main()` in Task 5. `info` dict keys: `source_url`, `title`, `duration`, `transcribed_at` (all strings, `duration` as string of seconds). `segments` is a list of `{"start": float, "text": str}` dicts.

- [ ] **Step 1: Write the failing tests**

```python
# docker/transcriber/tests/test_transcribe.py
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
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cd docker/transcriber && python3 -m pytest tests/test_transcribe.py -v`
Expected: `ModuleNotFoundError` or `ImportError` — `format_timestamp` / `render_transcript_md` don't exist yet in the empty `transcribe.py` placeholder from Task 2.

- [ ] **Step 3: Implement the two functions**

```python
# docker/transcriber/transcribe.py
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
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd docker/transcriber && python3 -m pytest tests/test_transcribe.py -v`
Expected: `3 passed`

(Run with plain `python3`/`pytest` on the host — these two functions have no GPU or network dependency, so there's no need to run them inside the container.)

- [ ] **Step 5: Commit**

```bash
git add docker/transcriber/transcribe.py docker/transcriber/tests/test_transcribe.py
git commit -m "Add transcript rendering functions with unit tests"
```

---

### Task 5: Wire up download + transcribe + main()

**Files:**
- Modify: `docker/transcriber/transcribe.py`

**Interfaces:**
- Consumes: `format_timestamp`, `render_transcript_md` from Task 4.
- Produces: a runnable CLI — `python3 transcribe.py <url>` — that writes `/output/transcripts/<video-id>.md` and exits non-zero with a single-line stderr message on download failure. This is the full container entrypoint behavior Task 6's skill relies on.

- [ ] **Step 1: Add the download, transcribe, and main wiring**

```python
# docker/transcriber/transcribe.py  (append below the Task 4 functions)
import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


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
```

- [ ] **Step 2: Rebuild the image with the real script**

Run: `docker compose build transcriber`
Expected: build succeeds.

- [ ] **Step 3: Sanity-check the error path with a bad URL**

Run: `docker compose run --rm transcriber "https://youtube.com/watch?v=doesnotexist000"`
Expected: exits non-zero, stderr starts with `ERROR: failed to download audio:`

- [ ] **Step 4: Run end-to-end against a short real public video (pick a ~2-3 minute one)**

Run: `docker compose run --rm transcriber "<short-public-youtube-url>"`
Expected: exits 0, prints `Wrote /output/transcripts/<id>.md`, and `output/transcripts/<id>.md` on the host contains YAML frontmatter followed by `[MM:SS]`-prefixed lines.

- [ ] **Step 5: Commit**

```bash
git add docker/transcriber/transcribe.py
git commit -m "Wire up yt-dlp download and faster-whisper transcription"
```

---

### Task 6: Claude skill

**Files:**
- Create: `.claude/skills/vid-to-knowledge/SKILL.md`

**Interfaces:**
- Consumes: `docker compose run --rm transcriber "<url>"` (Task 3/5) and its output file `./output/transcripts/<video-id>.md` (Task 5's frontmatter/segment format).
- Produces: `./output/knowledge/<video-id>.md`, written by the invoking agent, not by any script.

- [ ] **Step 1: Write the skill file**

```markdown
---
name: vid-to-knowledge
description: Turn a YouTube video into a structured knowledge Markdown file by transcribing it locally (Docker + GPU whisper) and synthesizing takeaways with Sonnet. Use when the user gives a YouTube URL and wants a knowledge doc, notes, or summary they can hand to another agent.
---

# vid-to-knowledge

Given a YouTube URL, produce a structured knowledge Markdown file at
`./output/knowledge/<video-id>.md`.

## Steps

1. From the project root, run the transcription container:

   ```bash
   docker compose run --rm transcriber "<youtube-url>"
   ```

   This downloads the video's audio and transcribes it locally on GPU
   (faster-whisper, no cloud API, no LLM keys involved in this step).

2. If the command exits non-zero, read its stderr and report the reason
   to the user verbatim (e.g. private/removed/geo-blocked video, or no
   audio track). Do not retry blindly — ask the user how they want to
   proceed.

3. On success, the container prints the transcript path, e.g.
   `Wrote /output/transcripts/abc123.md`. Read that file. It contains:
   - YAML frontmatter: `source_url`, `title`, `duration_seconds`,
     `transcribed_at`.
   - Body: lines prefixed with `[MM:SS]` timestamps.

4. **Using the Sonnet model**, synthesize a knowledge Markdown file from
   the transcript. Write it to `./output/knowledge/<video-id>.md`
   (same `<video-id>` as the transcript filename) with this structure:

   ```markdown
   ---
   source_url: <from transcript frontmatter>
   title: <from transcript frontmatter>
   synthesized_at: <current date, YYYY-MM-DD>
   ---

   ## Key Takeaways

   - <bullet per major point>

   ## Notable Quotes

   - [MM:SS] "<quote>"

   ## Open Questions

   - <anything the video raises but doesn't resolve>
   ```

   Prioritize accuracy and specificity over brevity — pull real quotes
   and timestamps from the transcript rather than paraphrasing from
   memory of the topic.

5. Report the output path (`./output/knowledge/<video-id>.md`) back to
   the user.

## Notes

- Non-English audio: Whisper auto-detects language; transcription quality
  is turbo-tier (slightly below full large-v3) but adequate.
- Very long videos (2-3hr): transcription time scales roughly linearly;
  this is expected, not an error.
- This skill never puts an LLM API key inside the Docker container — the
  synthesis step happens in your own context as the invoking agent.
```

- [ ] **Step 2: Verify the skill file is discoverable**

Run: `ls .claude/skills/vid-to-knowledge/SKILL.md`
Expected: file exists at that path.

- [ ] **Step 3: Commit**

```bash
git add .claude/skills/vid-to-knowledge/SKILL.md
git commit -m "Add vid-to-knowledge Claude skill"
```

---

## Manual End-to-End Verification (after all tasks complete)

- [ ] Run `docker compose run --rm --entrypoint nvidia-smi transcriber` — confirms GPU passthrough still works after all changes.
- [ ] Time a real ~30-minute YouTube video end-to-end via `docker compose run --rm transcriber "<url>"` — confirms the 2-3 minute target from the spec.
- [ ] Invoke the `vid-to-knowledge` skill against that transcript and confirm `./output/knowledge/<id>.md` is well-formed Markdown with all three sections populated with real content (not placeholders).
