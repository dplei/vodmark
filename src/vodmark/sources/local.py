from __future__ import annotations

import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from vodmark.ffmpeg import extract_frame, probe_duration
from vodmark.games.lol import (
    BOTTOM_HUD_STRIP_ROI,
    TOP_RIGHT_CLOCK_ROI,
    FrameObservation,
    cluster_clock_observations,
    crop_normalized,
    is_lol_hud_present,
    save_compact_hud_jpeg,
    segment_hud_observations,
    stack_hud_strips,
)
from vodmark.models import AnalysisResult, GameSegment, PipelineConfig
from vodmark.ocr import ClockOCR, RapidClockOCR
from vodmark.vlm import VLMConfig, identify_lol_champions


def _refine_end_time(
    video_path: Path,
    last_ts: int,
    upper_ts: int,
    tmp_dir: Path,
    seg_idx: int,
    ocr: ClockOCR,
    timeout_sec: float,
) -> int:
    lo = last_ts
    hi = upper_ts
    if hi - lo <= 2:
        return lo
    for iteration in range(6):
        mid = (lo + hi) // 2
        frame_path = tmp_dir / f"bin_{seg_idx}_{iteration}.jpg"
        if not extract_frame(video_path, mid, frame_path, timeout_sec=timeout_sec):
            hi = mid
            continue
        with Image.open(frame_path) as img:
            in_game = is_lol_hud_present(img)
            if not in_game:
                clock = ocr.read_clock(crop_normalized(img, TOP_RIGHT_CLOCK_ROI))
                in_game = clock is not None
        if in_game:
            lo = mid
        else:
            hi = mid
    return lo


def analyze_local_video(
    video_path: str | Path,
    config: PipelineConfig | None = None,
    *,
    ocr_backend: ClockOCR | None = None,
    vlm_config: VLMConfig | None = None,
) -> AnalysisResult:
    """Analyze a local video file using coarse seeks, clock-OCR clustering, and optional VLM."""
    cfg = config or PipelineConfig()
    path = Path(video_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    t0 = time.monotonic()
    duration = probe_duration(path, timeout_sec=cfg.frame_timeout_sec)

    if duration < cfg.min_duration_sec:
        return AnalysisResult(
            source=str(path),
            source_type="local",
            duration_sec=duration,
            game=cfg.game,
            skipped=True,
            skip_reason=f"duration_below_threshold ({duration}s < {cfg.min_duration_sec}s)",
            elapsed_sec=round(time.monotonic() - t0, 2),
        )

    ocr = ocr_backend or RapidClockOCR()
    timestamps = list(range(0, duration, cfg.coarse_step_sec))

    with tempfile.TemporaryDirectory(prefix="vodmark_") as tmp:
        tmp_dir = Path(tmp)

        # 1. Parallel coarse keyframe extraction
        def _grab(ts: int) -> tuple[int, Path | None]:
            out = tmp_dir / f"f_{ts}.jpg"
            ok = extract_frame(path, ts, out, timeout_sec=cfg.frame_timeout_sec)
            return ts, out if ok else None

        with ThreadPoolExecutor(max_workers=cfg.max_workers) as pool:
            extracted = list(pool.map(_grab, timestamps))

        # 2. Clock OCR + HUD presence check
        observations: list[FrameObservation] = []
        for ts, frame_path in extracted:
            if frame_path is None:
                continue
            with Image.open(frame_path) as img:
                hud = is_lol_hud_present(img)
                clock = ocr.read_clock(crop_normalized(img, TOP_RIGHT_CLOCK_ROI))
                observations.append(
                    FrameObservation(
                        ts=ts,
                        clock_sec=clock[0] if clock else None,
                        hud_in_game=hud,
                    )
                )

        # 3. Cluster clock observations (fallback to HUD heuristic if clock is occluded)
        segments: list[GameSegment] = cluster_clock_observations(
            observations,
            tolerance_sec=cfg.cluster_tolerance_sec,
            min_samples=cfg.min_cluster_samples,
            video_duration_sec=duration,
        )
        if not segments:
            segments = segment_hud_observations(
                observations,
                gap_merge_sec=cfg.gap_merge_sec,
                min_game_duration_sec=cfg.min_game_duration_sec,
                video_duration_sec=duration,
            )

        # 4. Binary search refinement for each match's end timestamp
        for seg in segments:
            upper = min(duration - 1, seg.end_sec + cfg.coarse_step_sec)
            seg.end_sec = _refine_end_time(
                path,
                seg.end_sec,
                upper,
                tmp_dir,
                seg.index,
                ocr,
                cfg.frame_timeout_sec,
            )
            seg.continues_to_next_part = (duration - seg.end_sec) <= 15

        # 5. Crop 1080p HUD strips & optionally identify champions in 1 VLM call
        hud_path_out: str | None = None
        hud_strips_count = 0
        vlm_tokens: dict[str, int] | None = None

        if segments and (cfg.enable_vlm or cfg.save_hud_path):
            strips: list[Image.Image] = []
            for seg in segments:
                pick_ts = max(seg.start_sec + 60, min(seg.end_sec - 30, seg.start_sec + 300))
                pick_ts = min(duration - 1, max(0, pick_ts))
                frame_path = tmp_dir / f"hud_{seg.index}.jpg"
                if extract_frame(path, pick_ts, frame_path, timeout_sec=cfg.frame_timeout_sec):
                    with Image.open(frame_path) as img:
                        strips.append(crop_normalized(img, BOTTOM_HUD_STRIP_ROI).copy())

            if strips:
                hud_strips_count = len(strips)
                stacked = stack_hud_strips(strips)
                if cfg.save_hud_path:
                    out_p = Path(cfg.save_hud_path).expanduser().resolve()
                    save_compact_hud_jpeg(stacked, out_p, max_bytes=cfg.max_hud_bytes)
                    hud_path_out = str(out_p)

                if cfg.enable_vlm:
                    vcfg = vlm_config or VLMConfig.from_env()
                    guesses, vlm_tokens = identify_lol_champions(stacked, len(strips), vcfg)
                    by_idx = {g.index: g for g in guesses}
                    for seg in segments:
                        if seg.index in by_idx:
                            seg.champion = by_idx[seg.index].champion_zh
                            seg.champion_en = by_idx[seg.index].champion_en

    return AnalysisResult(
        source=str(path),
        source_type="local",
        duration_sec=duration,
        game=cfg.game,
        elapsed_sec=round(time.monotonic() - t0, 2),
        vlm_tokens=vlm_tokens,
        hud_image_path=hud_path_out,
        hud_strips_count=hud_strips_count,
        segments=segments,
    )


def extract_local_video(
    video_path: str | Path,
    config: PipelineConfig | None = None,
    *,
    out_dir: str | Path | None = None,
    hud_out: str | Path | None = None,
    json_out: str | Path | None = None,
    ocr_backend: ClockOCR | None = None,
) -> AnalysisResult:
    """Zero-token, zero-API-key local extraction for edge nodes (e.g. Lubic-Agent)."""
    from dataclasses import replace

    from vodmark.formatter import format_json

    base_cfg = config or PipelineConfig()
    resolved_out_dir = Path(out_dir).expanduser().resolve() if out_dir else None
    if resolved_out_dir is not None:
        resolved_out_dir.mkdir(parents=True, exist_ok=True)

    resolved_hud_out: str | None
    if hud_out is not None:
        resolved_hud_out = str(Path(hud_out).expanduser().resolve())
    elif resolved_out_dir is not None:
        resolved_hud_out = str(resolved_out_dir / "hud.jpg")
    else:
        resolved_hud_out = base_cfg.save_hud_path

    extract_cfg = replace(
        base_cfg,
        enable_vlm=False,
        save_hud_path=resolved_hud_out,
    )
    result = analyze_local_video(
        video_path,
        config=extract_cfg,
        ocr_backend=ocr_backend,
        vlm_config=None,
    )

    resolved_json_out: Path | None = None
    if json_out is not None:
        resolved_json_out = Path(json_out).expanduser().resolve()
    elif resolved_out_dir is not None:
        resolved_json_out = resolved_out_dir / "segments.json"

    if resolved_json_out is not None:
        resolved_json_out.parent.mkdir(parents=True, exist_ok=True)
        resolved_json_out.write_text(format_json(result) + "\n", encoding="utf-8")

    return result
