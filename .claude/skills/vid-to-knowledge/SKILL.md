---
name: vid-to-knowledge
description: Use when the user gives a YouTube URL (or points at a YouTube video) and wants notes, a summary, key takeaways, notable quotes, open questions, or a reusable knowledge/reference doc distilled from it. Uses this project's local Docker + GPU transcription pipeline; not for non-YouTube URLs or local media files.
---

# vid-to-knowledge

Given a YouTube URL, produce `./output/knowledge/<video-id>.md`: a synthesized
knowledge doc (key takeaways, timestamped quotes, open questions) built from a
locally transcribed transcript. Two stages — (1) run the transcription
container, (2) synthesize the doc yourself.

## When NOT to use

- The URL is not a YouTube video (Vimeo, a raw file URL, a local media file, a
  podcast feed). This pipeline only handles what `yt-dlp` accepts and is
  validated only for YouTube.
- The user only wants the raw transcript, not a writeup. Run stage 1 and hand
  them `./output/transcripts/<video-id>.md`; skip stage 2.
- There is no YouTube URL in play. Do not search for a video or invent one.

## Stage 1 — transcribe

From the project root:

```bash
docker compose run --rm transcriber "<youtube-url>"
```

This downloads audio only and transcribes it locally on GPU (faster-whisper).
No API keys enter the container.

Interpret the result:

- **Success:** the last stdout line is `Wrote /output/transcripts/<video-id>.md`.
  That `/output/...` is the path *inside the container*; on the host the file is
  `./output/transcripts/<video-id>.md`. Note the `<video-id>` — you reuse it in
  stage 2.
- **Download failure (exit 1):** stderr contains a line beginning
  `ERROR: failed to download audio:` followed by yt-dlp's reason (private,
  age-gated, geo-blocked, removed, members-only, no audio track, or a broken
  extractor). Report that reason to the user verbatim and stop. Do NOT retry the
  same URL, and do NOT fall back to YouTube captions or any cloud transcription
  service.
- **Transcription failure:** the download succeeded but no `Wrote ...` line
  appears and the container exits non-zero with a Python traceback — commonly a
  CUDA/cuDNN/GPU error (e.g. `Unable to load libcudnn_ops`) or out-of-memory.
  Report the last line of the traceback and that the GPU transcription step
  failed, then stop. This is an environment problem, not something to work
  around in the agent.

Long videos (2–3 hr) are expected to take several minutes — transcription time
scales roughly linearly with length. A slow run is not a hang; do not abort it.

## Stage 2 — synthesize (use the Sonnet model)

Read the transcript at `./output/transcripts/<video-id>.md`. Its YAML
frontmatter has `source_url`, `title`, `duration_seconds`, `transcribed_at`; its
body is lines prefixed with `[MM:SS]` timestamps.

Use the **Sonnet** model for this step — writeup quality matters more than speed
here. Write `./output/knowledge/<video-id>.md` (same `<video-id>` as the
transcript) with exactly this structure:

```markdown
---
source_url: <copy from transcript frontmatter>
title: <copy from transcript frontmatter>
synthesized_at: <today's date, YYYY-MM-DD>
---

## Key Takeaways

- <one bullet per substantive point the video actually makes>

## Notable Quotes

- [MM:SS] "<verbatim quote from the transcript>"

## Open Questions

- <things the video raises but does not resolve>
```

Rules for the writeup:

- Draw every quote and timestamp directly from the transcript. Never paraphrase
  from prior knowledge of the topic, and never invent or estimate timestamps.
- Make takeaways specific to this video's claims, not generic background.
- If Whisper transcribed non-English audio, add a one-line note of the detected
  language directly under the frontmatter; quotes may stay in the original
  language.
- If the video genuinely raises no unresolved questions, keep the "Open
  Questions" heading with a single bullet saying so rather than deleting it.

Finally, report the output path `./output/knowledge/<video-id>.md` to the user.
