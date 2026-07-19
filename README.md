# vid-to-knowledge

Turn a YouTube video into a structured knowledge Markdown file, entirely
locally — no cloud transcription API, no LLM keys in the pipeline.

```
YouTube URL
    │
    ▼
docker compose run --rm transcriber "<url>"   (local GPU transcription)
    │
    ▼
./output/transcripts/<video-id>.md            (timestamped transcript)
    │
    ▼
Claude skill: vid-to-knowledge (Sonnet)       (synthesizes the writeup)
    │
    ▼
./output/knowledge/<video-id>.md              (takeaways, quotes, questions)
```

## Requirements

- Docker + Docker Compose
- An NVIDIA GPU with the `nvidia` container runtime configured
  (`docker info` should list `nvidia` under Runtimes)

## Usage

```bash
docker compose run --rm transcriber "https://www.youtube.com/watch?v=..."
```

This downloads the video's audio, transcribes it locally on GPU
(`faster-whisper`, model `large-v3-turbo`, int8), and writes a timestamped
transcript to `output/transcripts/<video-id>.md`.

To get a synthesized knowledge doc (key takeaways, notable quotes, open
questions) instead of just the raw transcript, use the `vid-to-knowledge`
Claude Code skill (`.claude/skills/vid-to-knowledge/SKILL.md`) — give an
agent a YouTube URL and it will run the container, read the transcript, and
write `output/knowledge/<video-id>.md`.

## Verified performance

A 53-minute real lecture transcribed in 51 seconds (~62x realtime) on an
RTX 4070 Laptop GPU — see
`docs/superpowers/specs/2026-07-19-vid-to-knowledge-design.md` for full
design notes, including a GPU-passthrough gotcha and its fix.

## Project layout

- `docker-compose.yml`, `docker/transcriber/` — the transcription service
- `.claude/skills/vid-to-knowledge/` — the Claude Code skill
- `docs/superpowers/specs/`, `docs/superpowers/plans/` — design spec and
  implementation plan for this project
