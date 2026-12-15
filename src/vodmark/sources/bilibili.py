from __future__ import annotations

import io
import json
import time
import urllib.request

from PIL import Image

from vodmark.games.lol import FrameObservation, is_lol_hud_present, segment_hud_observations
from vodmark.models import AnalysisResult, PipelineConfig

_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"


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
    t0 = time.monotonic()

    view = _fetch_json(f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}")
    pages = view.get("pages", [])
    target = next((p for p in pages if int(p["page"]) == part), None)
    if target is None:
        raise ValueError(f"Part P{part} not found in {bvid} (available: 1..{len(pages)})")

    cid = int(target["cid"])
    duration = int(target["duration"])
    source_label = f"{bvid}:P{part}"

    if duration < cfg.min_duration_sec:
        return AnalysisResult(
            source=source_label,
            source_type="bilibili_videoshot",
            duration_sec=duration,
            game=cfg.game,
            skipped=True,
            skip_reason=f"duration_below_threshold ({duration}s < {cfg.min_duration_sec}s)",
            elapsed_sec=round(time.monotonic() - t0, 2),
        )

    shot = _fetch_json(
        f"https://api.bilibili.com/x/player/videoshot?bvid={bvid}&cid={cid}&index=1"
    )
    x_len = int(shot["img_x_len"])
    y_len = int(shot["img_y_len"])
    x_size = int(shot["img_x_size"])
    y_size = int(shot["img_y_size"])
    urls: list[str] = shot.get("image") or []
    timestamps: list[int] = shot.get("index") or []

    sheets = [_fetch_image(u) for u in urls]
    per_sheet = x_len * y_len
    observations: list[FrameObservation] = []

    for idx, ts in enumerate(timestamps):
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

    return AnalysisResult(
        source=source_label,
        source_type="bilibili_videoshot",
        duration_sec=duration,
        game=cfg.game,
        elapsed_sec=round(time.monotonic() - t0, 2),
        segments=segments,
    )
