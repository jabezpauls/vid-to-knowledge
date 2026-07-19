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

**Entrypoint** (`transcribe.py`, `ENTRYPOINT ["python3", "transcribe.py"]`),
given a YouTube URL as its argument:
1. `yt-dlp -x --audio-format wav --write-info-json <url>` → download audio
   and metadata only.
   - If download fails (private/age-gated/geo-blocked/removed/no audio),
     exit non-zero with `ERROR: failed to download audio: <reason>` on
     stderr so the calling agent can report it instead of guessing.
2. Transcribe with `faster-whisper`, model `large-v3-turbo`,
   `compute_type="int8_float16"`, GPU device, `BatchedInferencePipeline`
   for extra throughput headroom.
3. Write output to the mounted volume as
   `./output/transcripts/<video-id>.md`:
   - YAML frontmatter: source URL, title, duration, transcribed-at.
   - Body: segment-level lines, each prefixed with an approximate
     timestamp (`[MM:SS]`), so the synthesis step can cite moments.
4. Print `Wrote /output/transcripts/<video-id>.md` and exit 0 on success.

**Language:** no explicit `--language` flag — let Whisper auto-detect.
English-first is the assumed common case but not hardcoded.

**Invocation:** `docker compose run --rm transcriber "<youtube-url>"`.
No long-running server, no exposed ports. Since the image's `ENTRYPOINT` is
`transcribe.py` (it takes a URL, not a shell command), the GPU sanity check
must override the entrypoint explicitly:
`docker compose run --rm --entrypoint nvidia-smi transcriber`.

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
| yt-dlp can't download (private/removed/geo-blocked/no audio) | Container exits non-zero, single-line `ERROR: failed to download audio: <reason>` on stderr |
| Download succeeds but transcription fails (GPU/CUDA/OOM error) | Container exits non-zero with a Python traceback; no `Wrote ...` line is printed — the skill treats any non-zero exit without that line as a transcription-stage failure |
| GPU not available / passthrough misconfigured | `docker compose run --rm --entrypoint nvidia-smi transcriber` sanity-checks this before real use |
| Very long video (2-3hr) | Works fine on VRAM; skill should note transcription time scales linearly, not flag as an error |
| Non-English audio | Whisper auto-detects and transcribes; quality is turbo's (slightly below full large-v3) but adequate |

## Testing

Manual verification only (no automated test suite for this — it's a thin
wrapper around external tools):
1. `docker compose run --rm --entrypoint nvidia-smi transcriber` — confirms GPU passthrough.
2. Run against a known short (~2-3 min) public YouTube video — confirms
   the full pipeline produces a well-formed transcript file.
3. Time a ~30-minute video end-to-end — confirms the 2-3 minute target.
4. Run the skill against the transcript — confirms the knowledge doc is
   well-formed Markdown with the expected sections.

## Verified results (2026-07-19)

- 19-second test video: transcribed correctly, well-formed transcript.
- 53-minute real lecture (MIT 6.006, 3201s): transcribed in **51 seconds**
  (~62x realtime) — well beyond the 2-3 min/30-min target once the GPU
  passthrough issue below was fixed.
- **GPU passthrough gotcha (fixed, not a design flaw):** on first real run,
  `cuInit` failed with `CUDA_ERROR_UNKNOWN` inside every container even
  though `nvidia-smi`/NVML worked fine on the host. Root cause: Docker's
  CDI spec (`/etc/cdi/nvidia.yaml`) had `/dev/nvidia-uvm`'s device major
  number stale from a previous boot — `nvidia_uvm`'s major is assigned
  dynamically per boot/module-load, so a cached CDI spec can point at a
  device that no longer exists. Fixed by regenerating the spec
  (`nvidia-ctk cdi generate`) and installing a systemd oneshot service
  (`nvidia-cdi-refresh.service`) that regenerates it after every boot, so
  this doesn't recur. Not specific to this project — any CDI-based GPU
  container on this class of setup could hit it.
