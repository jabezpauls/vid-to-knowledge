# vid-to-knowledge: design spec

## Purpose

Turn a YouTube video into a structured knowledge Markdown file an AI coding
agent can use as reference material, via a local (no cloud transcription
API) pipeline that's fast enough to transcribe a 30-minute video in roughly
2-3 minutes.

## Architecture

Two independent pieces, connected by a file on disk — no API keys ever
touch the Docker container:

```
YouTube URL
    │
    ▼
[docker compose run --rm transcriber <url>]   (one-shot container)
    │  yt-dlp: download audio-only
    │  faster-whisper (large-v3-turbo, int8_float16, GPU): transcribe
    ▼
./output/transcripts/<video-id>.md   (timestamped transcript + metadata)
    │
    ▼
[Claude skill: vid-to-knowledge]   (invoking agent, Sonnet model)
    │  read transcript, synthesize knowledge doc
    ▼
./output/knowledge/<video-id>.md   (takeaways, quotes, open questions)
```

## Component 1: Docker Compose transcription service

**Base image:** `nvidia/cuda:12.3.2-cudnn9-runtime-ubuntu22.04` — pinned
because CTranslate2 (faster-whisper's backend) requires CUDA 12 + cuDNN 9;
cuDNN-8 images fail silently at runtime with `Unable to load libcudnn_ops`.

**Installed in image:** `ffmpeg`, `yt-dlp` (unpinned/latest — YouTube
extractors break monthly, so we always want the newest), `faster-whisper`
(pip).

**GPU passthrough:** compose `deploy.resources.reservations.devices` with
`capabilities: [gpu]` — required explicitly or compose errors even though
the `nvidia` runtime is already registered on this machine (confirmed via
`docker info`).

**Model cache:** named volume mounted at `/root/.cache/huggingface` (or
`HF_HOME` env pointed at it) so `large-v3-turbo` (~1.5GB) downloads once,
not on every `--rm` run.

**Entrypoint script** (`entrypoint.sh` inside the image), given a YouTube
URL as its argument:
1. `yt-dlp -x --audio-format wav <url>` → download audio only.
   - If download fails (private/age-gated/geo-blocked/removed/no audio),
     exit non-zero with a clear, single-line reason on stderr so the
     calling agent can report it instead of guessing.
2. Transcribe with `faster-whisper`, model `large-v3-turbo`,
   `compute_type="int8_float16"`, GPU device, `BatchedInferencePipeline`
   for extra throughput headroom.
3. Write output to the mounted volume as
   `./output/transcripts/<video-id>.md`:
   - YAML frontmatter: source URL, title, duration, transcribed-at.
   - Body: segment-level lines, each prefixed with an approximate
     timestamp (`[MM:SS]`), so the synthesis step can cite moments.
4. Exit 0 on success.

**Language:** no explicit `--language` flag — let Whisper auto-detect.
English-first is the assumed common case but not hardcoded.

**Invocation:** `docker compose run --rm transcriber "<youtube-url>"`.
No long-running server, no exposed ports. A documented sanity-check command
(`docker compose run --rm transcriber nvidia-smi`) verifies GPU passthrough
before first real use.

**Explicitly out of scope:** speaker diarization, caption-fetch shortcut
(YouTube's existing captions are never used — always transcribe locally
for consistent quality/format), batch/multi-video queuing, an HTTP API.

## Component 2: Claude skill (`vid-to-knowledge`)

Location: `.claude/skills/vid-to-knowledge/SKILL.md`.

Instructs the invoking agent to, given a YouTube URL:
1. Run `docker compose run --rm transcriber "<url>"` from the project root.
2. On non-zero exit, surface the container's stderr reason to the user
   rather than retrying blindly.
3. Read the resulting transcript from `./output/transcripts/<video-id>.md`.
4. **Using the Sonnet model explicitly**, synthesize a knowledge Markdown
   file at `./output/knowledge/<video-id>.md` containing:
   - YAML frontmatter: source URL, title, date synthesized.
   - Key takeaways (bullet list).
   - Notable quotes, each with its approximate `[MM:SS]` timestamp.
   - Open questions / things the video didn't fully resolve.
5. Report the output path back to the user.

## Error handling summary

| Failure | Behavior |
|---|---|
| yt-dlp can't download (private/removed/geo-blocked/no audio) | Container exits non-zero, single-line reason on stderr |
| GPU not available / passthrough misconfigured | `nvidia-smi` sanity check documented in skill catches this before real use |
| Very long video (2-3hr) | Works fine on VRAM; skill should note transcription time scales linearly, not flag as an error |
| Non-English audio | Whisper auto-detects and transcribes; quality is turbo's (slightly below full large-v3) but adequate |

## Testing

Manual verification only (no automated test suite for this — it's a thin
wrapper around external tools):
1. `docker compose run --rm transcriber nvidia-smi` — confirms GPU passthrough.
2. Run against a known short (~2-3 min) public YouTube video — confirms
   the full pipeline produces a well-formed transcript file.
3. Time a ~30-minute video end-to-end — confirms the 2-3 minute target.
4. Run the skill against the transcript — confirms the knowledge doc is
   well-formed Markdown with the expected sections.
