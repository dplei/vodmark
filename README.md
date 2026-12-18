# vodmark

VodMark detects League of Legends match intervals and champions in recorded video. The same image runs a keyless extraction node or a private recognition center. No model is required for extraction or high-confidence icon matches.

**For Lubic v2** see [deployment, configuration and rollback](docs/deployment.md), [center JSON example](deploy/center.example.json), [v2 design](docs/v2-design.md) and [offline evaluation](docs/evaluation.md).

| Role | Default endpoint | Input |
| --- | --- | --- |
| `vodmark serve` | `POST 127.0.0.1:8090/v2/extract` | Absolute video path inside the allowed root and profile `lol` |
| `vodmark center` | `POST 127.0.0.1:8091/v2/resolve` | Part ID, profile, duration and extraction response |

Both services expose `GET /health`. Keep them private. The center needs a verified offline index and an exclusive persistent data directory. VLM fallback defaults to off. The older CLI examples below use separate credentials.

## Core Design

1. **0-Token Match Boundary Detection**
   - **Local 1080p video (`local`)**: Adaptive keyframe sampling (initial interval 60–120s) + local ONNX OCR on the top-right game clock (`MM:SS`) → 1D clustering on `video_ts - game_clock` (estimated start time) → binary search refinement for end time.
   - **Bilibili videoshot sprites (`bvid`)**: Downloads only the ~5 MB sprite sheets (`480×270`, 1 frame / 6s) and segments matches via bottom HUD pixel heuristics without downloading the video.
2. **Ultra-Low-Token Champion Recognition (Optional)**
   - Crops the bottom-center HUD (portrait + passive/Q/W/E/R skill icons, which stay consistent across skins and resist webcam overlays).
   - Stacks all detected matches into **one single JPEG** (< 100 KB) and calls any OpenAI-compatible VLM endpoint once.
3. **Production-Safe Defaults**
   - The CLI and v1 skip clips shorter than 600 seconds by default. V2 probes short clips for reliable continuation evidence.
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
  - HTTP 200 with `partial: true` indicates missing observations or interrupted work. Increasing the interval alone sets `adaptive: true` and leaves `partial: false`. Both flags can be true. Matches can be missed and end times can be approximate. An empty partial result does not establish that no games occurred. `elapsed_sec` measures extraction excluding queue time. A timeout before any observation or exhaustion of the hard deadline still returns 504.
  - For H.264 FLV files of at least 512 MiB with a readable AVC header and first keyframe, each sample reads at most two 8 MiB windows and decodes a temporary single-keyframe FLV. Observations use presentation timestamps relative to the first keyframe. For FLV splits with a nonzero start time, the final media tag is checked before converting an absolute end timestamp to elapsed duration. If decoding the opening frame fails, one extra 8 MiB window is allowed to find a replacement within the first 10 seconds. The retry shares the frame timeout and uses the replacement timestamp. Long GOPs or bitrate changes can cause misses. Other inputs use regular FFmpeg seeks.
  - `--workers` caps concurrent frame extractions per request. CPU affinity and cgroup CPU quotas can lower this cap. Each FFmpeg decoder, filter pipeline and encoder uses one thread.

### Local extraction diagnostics

The Sidecar response and local JSON include the following fields. The original interval is the requested `coarse_step_sec`.

| Field | Meaning |
| --- | --- |
| `planned_samples` | Number of targets at the original interval, before adaptation |
| `attempted_samples` | Coarse samples started, including failures and duplicates |
| `successful_samples` | Distinct observations processed, including frames without a readable clock. Per-segment `sample_count` counts only observations in that cluster. |
| `effective_step_sec` | Final coarse interval in seconds. Earlier batches may use shorter intervals. |
| `partial_reasons` | Unique reasons in first-occurrence order, empty if complete |
| `stage_timings` | Seconds for `probe`, `coarse_scan`, `refinement` and `hud`. Within the scan, `frame_extraction` sums worker time and `ocr` includes image loading and HUD checks. These overlap and should not be added to the scan total. |

Coarse reasons are `coarse_budget_exhausted` (no affordable next sample), `coarse_scan_timeout`, `coarse_ocr_timeout`, `coarse_frame_failed`, `coarse_duplicate_timestamp` and `coarse_circuit_breaker`. Later deadlines produce `refinement_timeout` or `hud_timeout`. V2 can report samples even for a skipped short clip.

`vodmark serve` writes an `extract_summary` JSON record to stderr for each returned extraction, including queue and request times, segment and HUD counts, and diagnostics. Timeouts before a result log `extract_timeout`. Summaries omit file paths and image data. A failed FFmpeg call logs `ffmpeg_failure` with the timeout or exit status and a short error excerpt. A successful opening-frame retry logs `frame_recovered` with the actual timestamp.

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

See [docs/design.md](docs/design.md) for the historical v1 architecture, `segments.json` schema, benchmark numbers, Lubic-Agent pre-delete gate protocol, and cloud/T630 deployment patterns.

### Legacy icon-only service (v1)

Run one instance beside the controller. Agents keep using the existing extract
endpoint. Build a pinned index from Riot Data Dragon once, then serve it offline.

```bash
uv run python -m vodmark.icons build 16.24.1 /path/to/lol.npz
uv run python -m vodmark.icons serve /path/to/lol.npz --host 127.0.0.1 --port 8091
```

For Docker, use the same vodmark image with `python -m vodmark.icons` as the
command. Mount the index read-only for serving, readable by the container user.
Bind to 0.0.0.0 only on a private controller network without publishing the port.
The service has no authentication. Rebuild and restart to change patches.
It needs neither a recording mount nor a VLM key.

`POST /v1/identify` takes a raw JPEG (up to 512 KiB) and `X-Hud-Rows` (1–12
equal-height crops). The response contains the patch, per-row candidates and
QWER similarities, accepted games and unresolved 1-based row numbers. Mixed
results include a base64 JPEG of just the remaining rows in order. Use the
original image if all rows are unresolved. These are similarity scores, not
probabilities. Initial acceptance requires three scores of at least 0.68, a
best-three mean of at least 0.78 and a lead of at least 0.12. Validate these
thresholds against labeled recordings before interpreting coverage or accuracy.
