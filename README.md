# vodmark

**Fast, ultra-low-token VOD chapter & champion detector for gaming recordings** (starting with League of Legends).

`vodmark` locates every match (`start`–`end`) in a long gaming recording with **0 AI tokens** in seconds, and optionally identifies the champion played in each match with **~400 tokens total per 1-hour video** by packing cropped HUD strips into a single image.

## Core Design

1. **0-Token Match Boundary Detection**
   - **Local 1080p video (`local`)**: Adaptive keyframe sampling (initial interval 60–120s) + local ONNX OCR on the top-right game clock (`MM:SS`) → 1D clustering on `video_ts - game_clock` (exact start time with ~0s jitter) → binary search refinement for end time.
   - **Bilibili videoshot sprites (`bvid`)**: Downloads only the ~5 MB sprite sheets (`480×270`, 1 frame / 6s) and segments matches via bottom HUD pixel heuristics without downloading the video.
2. **Ultra-Low-Token Champion Recognition (Optional)**
   - Crops the bottom-center HUD (portrait + passive/Q/W/E/R skill icons, which stay consistent across skins and resist webcam overlays).
   - Stacks all detected matches into **one single JPEG** (< 100 KB) and calls any OpenAI-compatible VLM endpoint once.
3. **Production-Safe Defaults**
   - Skips short clips (`< 600s` by default, configurable via `--min-duration`).
   - All `ffmpeg` / `ffprobe` subprocesses run in isolated process groups (`start_new_session=True`), enforce `-nostdin` and `stdin=DEVNULL`, and kill the entire process group on timeout.
   - Global extraction timeout budget (`--timeout`, default `45s`) with consecutive-failure circuit breaking.
   - Limits ONNX Runtime threads and protects OCR calls with a lock for safe reuse in Sidecar mode.

## Quick Start

```bash
# Install dependencies (Python 3.12 recommended via uv)
uv sync --python 3.12 --extra dev
```

### Co-Located Sidecar HTTP Service (Recommended for Lubic-Agent)

Run `vodmark serve` to keep RapidOCR warm in memory and expose a lightweight stdlib HTTP API:

```bash
uv run vodmark serve --host 127.0.0.1 --port 8090 --workers 2 --max-concurrency 2 --allowed-dir /rec
```

Endpoints:
- `GET /health` → `200 OK` `{"status": "ok", "version": "0.1.0"}`
- `POST /v1/extract` → accepts `{video_path, game="lol", min_duration_sec=600, coarse_step_sec=120, timeout_sec=45, max_hud_bytes=100000}` and returns `schema_version`, `game`, `duration_sec`, `partial`, `elapsed_sec`, `skipped`, `skip_reason`, `segments`, `hud_strip_segment_indices`, and `hud_jpeg_base64`.
  - A 40s budget reserves 8s for refinement and finalization. Optional frame work stops at 35s to leave room for in-flight OCR, cached HUD assembly and output. The first and last scheduled samples are processed first. Each batch uses measured decoding and OCR time to adjust the remaining spacing.
  - HTTP 200 with `partial: true` indicates reduced sampling, lost samples or interrupted refinement/HUD retries. Matches can be missed and end times can be approximate. An empty partial result does not establish that no games occurred. `elapsed_sec` measures extraction excluding queue time. A timeout before any observation or exhaustion of the hard deadline still returns 504.
  - For H.264 FLV files of at least 512 MiB with a readable AVC header and first keyframe, each sample reads at most two 8 MiB windows and decodes a temporary single-keyframe FLV. Observations use presentation timestamps relative to the first keyframe. For FLV splits with a nonzero start time, the final media tag is checked before converting an absolute end timestamp to elapsed duration. Long GOPs or bitrate changes can cause misses. Other inputs use regular FFmpeg seeks.
  - `--workers` caps concurrent frame extractions per request. CPU affinity and cgroup CPU quotas can lower this cap. Each FFmpeg decoder, filter pipeline and encoder uses one thread.

Docker deployment (bind loopback only, or communicate over an internal Compose network without exposing port 8090 publicly; pass `--allowed-dir /rec` to restrict readable video paths):

```bash
docker build -t vodmark:latest .
docker run --rm -p 127.0.0.1:8090:8090 -v ./rec:/rec:ro --cpus=1.0 --memory=512m \
  vodmark:latest vodmark serve --host 0.0.0.0 --port 8090 --workers 2 --allowed-dir /rec
```

### Two-Stage CLI Workflow (Keyless Edge + Centralized VLM)

Split keyless local extraction (`extract`) from centralized keyed VLM recognition (`identify`):

```bash
# Stage 1 (Edge node, 0 tokens, NO API key needed):
# Produces out/segments.json and a compact stacked out/hud.jpg (< 100 KB)
uv run vodmark extract /path/to/recording.mp4 --out-dir ./out --game lol --step 60 --workers 2 --timeout 45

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
