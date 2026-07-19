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
