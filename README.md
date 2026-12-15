# vodmark

**Fast, ultra-low-token VOD chapter & champion detector for gaming recordings** (starting with League of Legends).

`vodmark` locates every match (`start`–`end`) in a long gaming recording with **0 AI tokens** in seconds, and optionally identifies the champion played in each match with **~400 tokens total per 1-hour video** by packing cropped HUD strips into a single image.

## Core Design

1. **0-Token Match Boundary Detection**
   - **Local 1080p video (`local`)**: Coarse `ffmpeg` keyframe seeks (every 60–120s) + local ONNX OCR on the top-right game clock (`MM:SS`) → 1D clustering on `video_ts - game_clock` (exact start time with ~0s jitter) → binary search refinement for end time.
   - **Bilibili videoshot sprites (`bvid`)**: Downloads only the ~5 MB sprite sheets (`480×270`, 1 frame / 6s) and segments matches via bottom HUD pixel heuristics without downloading the video.
2. **Ultra-Low-Token Champion Recognition (Optional)**
   - Crops the bottom-center HUD (portrait + passive/Q/W/E/R skill icons, which stay consistent across skins and resist webcam overlays).
   - Stacks all detected matches into **one single JPEG** (< 100 KB) and calls any OpenAI-compatible VLM endpoint once.
3. **Production-Safe Defaults**
   - Skips short clips (`< 600s` by default, configurable via `--min-duration`).
   - All `ffmpeg` subprocesses enforce `-nostdin`, `stdin=DEVNULL`, and hard `max_timeout`.

## Quick Start

```bash
# Install dependencies (Python 3.12 recommended via uv)
uv sync --python 3.12 --extra dev
```

### Two-Stage Workflow (Recommended for Edge / Lubic-Agent + Control Plane)

Split keyless local extraction (`extract`) from centralized keyed VLM recognition (`identify`):

```bash
# Stage 1 (Edge node, 0 tokens, NO API key needed):
# Produces out/segments.json and a compact stacked out/hud.jpg (< 100 KB)
uv run vodmark extract /path/to/recording.mp4 --out-dir ./out --step 60

# Stage 2 (Control plane / server with VLM credentials):
# Option A: Backfill champions into segments.json and render Bilibili jump timestamps
OPENAI_BASE_URL="https://openrouter.ai/api/v1" \
OPENAI_API_KEY="sk-..." \
VODMARK_VLM_MODEL="google/gemini-3.5-flash-lite" \
uv run vodmark identify --probe ./out/segments.json --out ./out/segments_filled.json --format bilibili

# Option B: Identify directly from a stacked HUD image
uv run vodmark identify ./out/hud.jpg --games 2 --format json
```

### One-Shot Workflow (Standalone Personal Use)

```bash
# 1) Analyze a local recording (0-token boundary detection)
uv run vodmark analyze /path/to/recording.mp4

# 2) Analyze a local recording + identify champions via OpenAI-compatible VLM
OPENAI_BASE_URL="https://openrouter.ai/api/v1" \
OPENAI_API_KEY="sk-..." \
VODMARK_VLM_MODEL="google/gemini-3.5-flash-lite" \
uv run vodmark analyze /path/to/recording.mp4 --vlm

# 3) Analyze an existing Bilibili video via videoshot sprites (no video download)
uv run vodmark analyze BV1RaUFzcEsW --part 1 --format bilibili
```

### VLM Environment Variables

`vodmark identify` and `vodmark analyze --vlm` resolve credentials in the following order:

1. `VODMARK_VLM_BASE_URL` / `VODMARK_VLM_API_KEY` / `VODMARK_VLM_MODEL`
2. `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `OPENAI_MODEL`
3. `T630_KEYGW_OPENROUTER_V1_BASE_URL` / `T630_KEYGW_API_KEY` (T630 KeyGW local dev)

## Architecture & Integration

See [docs/design.md](docs/design.md) for the full architecture, `segments.json` schema, benchmark numbers, Lubic-Agent pre-delete gate protocol, and cloud/T630 deployment patterns.
