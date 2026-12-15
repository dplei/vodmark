from __future__ import annotations

import io
import json
import math
import socket
import time
import urllib.error
import urllib.request

from PIL import Image

from vodmark.games.lol import FrameObservation, is_lol_hud_present, segment_hud_observations
from vodmark.models import (
    AnalysisResult,
    ExtractionTimeoutError,
    PipelineConfig,
    validate_game,
)

_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
_DEFAULT_HTTP_TIMEOUT_SEC = 15.0


def _check_deadline(deadline: float | None, stage: str) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise ExtractionTimeoutError(f"Extraction timed out during {stage}.")


def _remaining_http_timeout(deadline: float | None, stage: str) -> float:
    if deadline is None:
        return _DEFAULT_HTTP_TIMEOUT_SEC
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ExtractionTimeoutError(f"Extraction timed out during {stage}.")
    return min(_DEFAULT_HTTP_TIMEOUT_SEC, remaining)


def _fetch_json_with_budget(url: str, deadline: float | None, stage: str) -> dict:
    timeout = _remaining_http_timeout(deadline, stage)
    try:
        data = _fetch_json(url, timeout_sec=timeout)
    except (TimeoutError, socket.timeout) as exc:
        raise ExtractionTimeoutError(f"Extraction timed out during {stage}.") from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)) or (
            deadline is not None and time.monotonic() >= deadline
        ):
            raise ExtractionTimeoutError(f"Extraction timed out during {stage}.") from exc
        raise
    _check_deadline(deadline, stage)
    return data


def _fetch_image_with_budget(url: str, deadline: float | None, stage: str) -> Image.Image:
    timeout = _remaining_http_timeout(deadline, stage)
    try:
        img = _fetch_image(url, timeout_sec=timeout)
    except (TimeoutError, socket.timeout) as exc:
        raise ExtractionTimeoutError(f"Extraction timed out during {stage}.") from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (TimeoutError, socket.timeout)) or (
            deadline is not None and time.monotonic() >= deadline
        ):
            raise ExtractionTimeoutError(f"Extraction timed out during {stage}.") from exc
        raise
    _check_deadline(deadline, stage)
    return img


def _fetch_json(url: str, timeout_sec: float = 15.0) -> dict:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": _UA, "Referer": "https://www.bilibili.com/"},
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if data.get("code") != 0:
        raise RuntimeError(f"Bilibili API error ({data.get('code')}): {data.get('message')}")
    return data["data"]


def _fetch_image(url: str, timeout_sec: float = 15.0) -> Image.Image:
    full_url = f"https:{url}" if url.startswith("//") else url
    req = urllib.request.Request(
        full_url,
        headers={"User-Agent": _UA, "Referer": "https://www.bilibili.com/"},
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw = resp.read()
    return Image.open(io.BytesIO(raw)).convert("RGB")


def analyze_bilibili_videoshot(
    bvid: str,
    part: int = 1,
    config: PipelineConfig | None = None,
) -> AnalysisResult:
    """Segment matches in an existing Bilibili video via public videoshot sprite sheets (0 video download)."""
    cfg = config or PipelineConfig()
    validate_game(cfg.game)
    if not math.isfinite(cfg.total_timeout_sec):
        raise ValueError(f"total_timeout_sec must be finite, got {cfg.total_timeout_sec}")
    t0 = time.monotonic()
    deadline = (t0 + cfg.total_timeout_sec) if cfg.total_timeout_sec > 0 else None

    view = _fetch_json_with_budget(
        f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}",
        deadline,
        "bilibili_view",
    )
    pages = view.get("pages", [])
    target = next((p for p in pages if int(p["page"]) == part), None)
    if target is None:
        raise ValueError(f"Part P{part} not found in {bvid} (available: 1..{len(pages)})")

    cid = int(target["cid"])
    duration = int(target["duration"])
    source_label = f"{bvid}:P{part}"

    if duration < cfg.min_duration_sec:
        _check_deadline(deadline, "bilibili_view")
        return AnalysisResult(
            source=source_label,
            source_type="bilibili_videoshot",
            duration_sec=duration,
            game=cfg.game,
            skipped=True,
            skip_reason=f"duration_below_threshold ({duration}s < {cfg.min_duration_sec}s)",
            elapsed_sec=round(time.monotonic() - t0, 2),
        )

    shot = _fetch_json_with_budget(
        f"https://api.bilibili.com/x/player/videoshot?bvid={bvid}&cid={cid}&index=1",
        deadline,
        "bilibili_videoshot",
    )
    x_len = int(shot.get("img_x_len", 0))
    y_len = int(shot.get("img_y_len", 0))
    x_size = int(shot.get("img_x_size", 0))
    y_size = int(shot.get("img_y_size", 0))
    urls: list[str] = shot.get("image") or []
    timestamps: list[int] = shot.get("index") or []

    if x_len <= 0 or y_len <= 0 or x_size <= 0 or y_size <= 0:
        raise RuntimeError(
            f"Invalid Bilibili videoshot grid dimensions: "
            f"img_x_len={x_len}, img_y_len={y_len}, img_x_size={x_size}, img_y_size={y_size}"
        )

    if not urls or not timestamps:
        _check_deadline(deadline, "bilibili_videoshot")
        return AnalysisResult(
            source=source_label,
            source_type="bilibili_videoshot",
            duration_sec=duration,
            game=cfg.game,
            elapsed_sec=round(time.monotonic() - t0, 2),
            segments=[],
        )

    sheets = [
        _fetch_image_with_budget(u, deadline, "bilibili_sprite_fetch")
        for u in urls
    ]
    per_sheet = x_len * y_len
    observations: list[FrameObservation] = []

    for idx, ts in enumerate(timestamps):
        _check_deadline(deadline, "bilibili_frame_scan")
        sheet_idx = idx // per_sheet
        if sheet_idx >= len(sheets):
            break
        pos = idx % per_sheet
        col = pos % x_len
        row = pos // x_len
        frame = sheets[sheet_idx].crop(
            (col * x_size, row * y_size, (col + 1) * x_size, (row + 1) * y_size)
        )
        observations.append(FrameObservation(ts=int(ts), hud_in_game=is_lol_hud_present(frame)))

    segments = segment_hud_observations(
        observations,
        gap_merge_sec=cfg.gap_merge_sec,
        min_game_duration_sec=cfg.min_game_duration_sec,
        video_duration_sec=duration,
    )

    _check_deadline(deadline, "bilibili_finalize")
    return AnalysisResult(
        source=source_label,
        source_type="bilibili_videoshot",
        duration_sec=duration,
        game=cfg.game,
        elapsed_sec=round(time.monotonic() - t0, 2),
        segments=segments,
    )
