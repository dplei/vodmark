from __future__ import annotations

import logging
import math
import tempfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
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
from vodmark.models import (
    AnalysisResult,
    ExtractionCancelledError,
    ExtractionTimeoutError,
    GameSegment,
    PipelineConfig,
    validate_game,
)
from vodmark.ocr import ClockOCR, RapidClockOCR
from vodmark.vlm import VLMConfig, backfill_champions, identify_lol_champions

logger = logging.getLogger(__name__)

_MAX_CONSECUTIVE_COARSE_FAILURES = 5
_HUD_RETRY_OFFSETS = (0, 30, -30, 90, -90)
_HUD_MAX_ATTEMPTS = 4


def _remaining_budget(deadline: float | None, frame_timeout: float, stage: str) -> float:
    if deadline is None:
        return frame_timeout
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ExtractionTimeoutError(f"Extraction timed out during {stage}.")
    return min(frame_timeout, remaining)


def _check_deadline(deadline: float | None, stage: str) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise ExtractionTimeoutError(f"Extraction timed out during {stage}.")


def _check_cancelled(cancel_event: threading.Event | None, stage: str) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ExtractionCancelledError(f"Extraction cancelled during {stage}.")


def _call_probe_duration(
    video_path: Path,
    *,
    timeout_sec: float,
    cancel_event: threading.Event | None,
) -> int:
    if cancel_event is not None:
        return probe_duration(video_path, timeout_sec=timeout_sec, cancel_event=cancel_event)
    return probe_duration(video_path, timeout_sec=timeout_sec)


def _call_extract_frame(
    video_path: Path,
    timestamp_sec: int,
    out_path: Path,
    *,
    timeout_sec: float,
    cancel_event: threading.Event | None,
) -> bool:
    if cancel_event is not None:
        return extract_frame(
            video_path,
            timestamp_sec,
            out_path,
            timeout_sec=timeout_sec,
            cancel_event=cancel_event,
        )
    return extract_frame(video_path, timestamp_sec, out_path, timeout_sec=timeout_sec)


def validate_pipeline_config(cfg: PipelineConfig) -> None:
    """Validate numeric bounds on PipelineConfig."""
    if cfg.max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {cfg.max_workers}")
    if cfg.coarse_step_sec < 1:
        raise ValueError(f"coarse_step_sec must be >= 1, got {cfg.coarse_step_sec}")
    if not math.isfinite(cfg.frame_timeout_sec) or cfg.frame_timeout_sec <= 0:
        raise ValueError(f"frame_timeout_sec must be > 0, got {cfg.frame_timeout_sec}")
    if not math.isfinite(cfg.total_timeout_sec):
        raise ValueError(f"total_timeout_sec must be finite, got {cfg.total_timeout_sec}")
    if cfg.min_duration_sec < 0:
        raise ValueError(f"min_duration_sec must be >= 0, got {cfg.min_duration_sec}")
    if cfg.max_hud_bytes <= 0:
        raise ValueError(f"max_hud_bytes must be > 0, got {cfg.max_hud_bytes}")


def _read_clock_with_budget(
    ocr: ClockOCR,
    crop: Image.Image,
    deadline: float | None,
    stage: str,
) -> tuple[int, str] | None:
    if isinstance(ocr, RapidClockOCR) and deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ExtractionTimeoutError(f"Extraction timed out during {stage}.")
        result = ocr.read_clock(crop, timeout_sec=remaining)
    else:
        result = ocr.read_clock(crop)
    _check_deadline(deadline, stage)
    return result


def _compute_hud_target_ts(seg: GameSegment, duration: int) -> int:
    """Pick a mid-game timestamp where Q/W/E/R are typically unlocked (lv6+, ~8min+)."""
    max_ts = max(0, duration - 1)
    lo = min(max_ts, max(0, seg.start_sec))
    hi = min(max_ts, max(lo, seg.end_sec))
    seg_len = hi - lo
    if seg_len <= 90:
        return (lo + hi) // 2
    mid = lo + seg_len // 2
    preferred = max(mid, lo + 480)
    upper_safe = max(lo + 60, hi - 60)
    target = min(upper_safe, preferred)
    return min(hi, max(lo, target))


def _build_hud_candidate_timestamps(seg: GameSegment, duration: int) -> list[int]:
    max_ts = max(0, duration - 1)
    lo = min(max_ts, max(0, seg.start_sec))
    hi = min(max_ts, max(lo, seg.end_sec))
    target = _compute_hud_target_ts(seg, duration)

    candidates: list[int] = []
    seen: set[int] = set()
    for offset in _HUD_RETRY_OFFSETS:
        cand = min(hi, max(lo, target + offset))
        if cand not in seen:
            seen.add(cand)
            candidates.append(cand)
        if len(candidates) >= _HUD_MAX_ATTEMPTS:
            break
    return candidates


def _refine_end_time(
    video_path: Path,
    last_ts: int,
    upper_ts: int,
    tmp_dir: Path,
    seg_idx: int,
    ocr: ClockOCR,
    timeout_sec: float,
    *,
    prefer_clock: bool = False,
    deadline: float | None = None,
    cancel_event: threading.Event | None = None,
) -> int:
    lo = last_ts
    hi = upper_ts
    if hi - lo <= 2:
        return lo
    for iteration in range(6):
        _check_cancelled(cancel_event, "binary_search_refinement")
        call_timeout = _remaining_budget(deadline, timeout_sec, "binary_search_refinement")
        mid = (lo + hi) // 2
        frame_path = tmp_dir / f"bin_{seg_idx}_{iteration}.jpg"
        if not _call_extract_frame(
            video_path,
            mid,
            frame_path,
            timeout_sec=call_timeout,
            cancel_event=cancel_event,
        ):
            _check_cancelled(cancel_event, "binary_search_refinement")
            _check_deadline(deadline, "binary_search_refinement")
            hi = mid
            continue
        with Image.open(frame_path) as img:
            if prefer_clock:
                clock = _read_clock_with_budget(
                    ocr,
                    crop_normalized(img, TOP_RIGHT_CLOCK_ROI),
                    deadline,
                    "binary_search_refinement",
                )
                in_game = clock is not None
            else:
                in_game = is_lol_hud_present(img)
                if not in_game:
                    clock = _read_clock_with_budget(
                        ocr,
                        crop_normalized(img, TOP_RIGHT_CLOCK_ROI),
                        deadline,
                        "binary_search_refinement",
                    )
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
    cancel_event: threading.Event | None = None,
) -> AnalysisResult:
    """Analyze a local video file using coarse seeks, clock-OCR clustering, and optional VLM."""
    cfg = config or PipelineConfig()
    validate_game(cfg.game)
    validate_pipeline_config(cfg)
    _check_cancelled(cancel_event, "init")

    path = Path(video_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    t0 = time.monotonic()
    deadline = (t0 + cfg.total_timeout_sec) if cfg.total_timeout_sec > 0 else None

    probe_timeout = _remaining_budget(deadline, cfg.frame_timeout_sec, "probe_duration")
    try:
        duration = _call_probe_duration(
            path,
            timeout_sec=probe_timeout,
            cancel_event=cancel_event,
        )
    except ExtractionCancelledError:
        raise
    except RuntimeError as exc:
        _check_cancelled(cancel_event, "probe_duration")
        if deadline is not None and time.monotonic() >= deadline:
            raise ExtractionTimeoutError(
                f"Extraction timed out during probe_duration after {cfg.total_timeout_sec}s."
            ) from exc
        raise
    _check_cancelled(cancel_event, "probe_duration")
    _check_deadline(deadline, "probe_duration")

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

    _check_cancelled(cancel_event, "ocr_init")
    _check_deadline(deadline, "ocr_init")
    ocr = ocr_backend or RapidClockOCR()
    timestamps = list(range(0, duration, cfg.coarse_step_sec))

    with tempfile.TemporaryDirectory(prefix="vodmark_") as tmp:
        tmp_dir = Path(tmp)

        # 1. Parallel coarse keyframe extraction with global deadline & failure circuit breaker
        abort_event = threading.Event()
        state_lock = threading.Lock()
        consecutive_failures = 0
        timeout_triggered = False

        def _grab(ts: int) -> tuple[int, Path | None]:
            nonlocal consecutive_failures, timeout_triggered
            if abort_event.is_set() or (cancel_event is not None and cancel_event.is_set()):
                abort_event.set()
                return ts, None
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    with state_lock:
                        timeout_triggered = True
                    abort_event.set()
                    return ts, None
                call_timeout = min(cfg.frame_timeout_sec, rem)
            else:
                call_timeout = cfg.frame_timeout_sec

            out = tmp_dir / f"f_{ts}.jpg"
            ok = _call_extract_frame(
                path,
                ts,
                out,
                timeout_sec=call_timeout,
                cancel_event=cancel_event,
            )
            if cancel_event is not None and cancel_event.is_set():
                abort_event.set()
                return ts, None
            with state_lock:
                if ok:
                    consecutive_failures = 0
                else:
                    if deadline is not None and time.monotonic() >= deadline:
                        timeout_triggered = True
                        abort_event.set()
                    else:
                        consecutive_failures += 1
                        if consecutive_failures >= _MAX_CONSECUTIVE_COARSE_FAILURES:
                            logger.warning(
                                "Coarse scan circuit breaker tripped after %d consecutive frame failures on %s",
                                consecutive_failures,
                                path,
                            )
                            abort_event.set()
            return ts, out if ok else None

        extracted: list[tuple[int, Path | None]] = []
        with ThreadPoolExecutor(max_workers=max(1, cfg.max_workers)) as pool:
            futures: list[Future[tuple[int, Path | None]]] = [
                pool.submit(_grab, ts) for ts in timestamps
            ]
            for fut in as_completed(futures):
                if fut.cancelled():
                    continue
                extracted.append(fut.result())
                if abort_event.is_set() or (cancel_event is not None and cancel_event.is_set()):
                    abort_event.set()
                    for pending in futures:
                        pending.cancel()

        _check_cancelled(cancel_event, "coarse_scan")
        if timeout_triggered:
            raise ExtractionTimeoutError(
                f"Extraction timed out during coarse scan after {cfg.total_timeout_sec}s."
            )
        _check_deadline(deadline, "coarse_scan")
        extracted.sort(key=lambda item: item[0])

        # 2. Clock OCR + HUD presence check
        observations: list[FrameObservation] = []
        coarse_in_game_frames: dict[int, Path] = {}
        for ts, frame_path in extracted:
            _check_cancelled(cancel_event, "clock_ocr")
            _check_deadline(deadline, "clock_ocr")
            if frame_path is None:
                continue
            with Image.open(frame_path) as img:
                hud = is_lol_hud_present(img)
                clock = _read_clock_with_budget(
                    ocr,
                    crop_normalized(img, TOP_RIGHT_CLOCK_ROI),
                    deadline,
                    "clock_ocr",
                )
                if hud:
                    coarse_in_game_frames[ts] = frame_path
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
            _check_cancelled(cancel_event, "binary_search_refinement")
            upper = min(duration - 1, seg.end_sec + cfg.coarse_step_sec)
            seg.end_sec = _refine_end_time(
                path,
                seg.end_sec,
                upper,
                tmp_dir,
                seg.index,
                ocr,
                cfg.frame_timeout_sec,
                prefer_clock=(seg.detection_method == "clock_ocr"),
                deadline=deadline,
                cancel_event=cancel_event,
            )
            seg.continues_to_next_part = (duration - seg.end_sec) <= 15

        # 5. Crop 1080p HUD strips (validated) & optionally identify champions in 1 VLM call
        hud_path_out: str | None = None
        hud_strips_count = 0
        hud_strip_segment_indices: list[int] = []
        vlm_tokens: dict[str, int] | None = None

        if segments and (cfg.enable_vlm or cfg.save_hud_path):
            strips: list[Image.Image] = []
            for seg in segments:
                _check_cancelled(cancel_event, "hud_extraction")
                _check_deadline(deadline, "hud_extraction")
                target_ts = _compute_hud_target_ts(seg, duration)

                # Prefer reusing a coarse-scan frame already confirmed in-game within [start, end]
                reusable_ts = [
                    ts
                    for ts, fp in coarse_in_game_frames.items()
                    if seg.start_sec <= ts <= seg.end_sec and fp.is_file()
                ]
                if reusable_ts:
                    best_ts = min(reusable_ts, key=lambda ts: abs(ts - target_ts))
                    with Image.open(coarse_in_game_frames[best_ts]) as img:
                        strips.append(crop_normalized(img, BOTTOM_HUD_STRIP_ROI).copy())
                    hud_strip_segment_indices.append(seg.index)
                    continue

                # Fallback: extract candidate frames around target_ts and verify HUD presence
                candidates = _build_hud_candidate_timestamps(seg, duration)
                for attempt_idx, cand_ts in enumerate(candidates):
                    _check_cancelled(cancel_event, "hud_extraction")
                    call_timeout = _remaining_budget(
                        deadline, cfg.frame_timeout_sec, "hud_extraction"
                    )
                    frame_path = tmp_dir / f"hud_{seg.index}_{attempt_idx}.jpg"
                    if not _call_extract_frame(
                        path,
                        cand_ts,
                        frame_path,
                        timeout_sec=call_timeout,
                        cancel_event=cancel_event,
                    ):
                        _check_cancelled(cancel_event, "hud_extraction")
                        _check_deadline(deadline, "hud_extraction")
                        continue
                    with Image.open(frame_path) as img:
                        if is_lol_hud_present(img):
                            strips.append(crop_normalized(img, BOTTOM_HUD_STRIP_ROI).copy())
                            hud_strip_segment_indices.append(seg.index)
                            break

            if strips:
                hud_strips_count = len(strips)
                stacked = stack_hud_strips(strips)
                if cfg.save_hud_path:
                    out_p = Path(cfg.save_hud_path).expanduser().resolve()
                    save_compact_hud_jpeg(stacked, out_p, max_bytes=cfg.max_hud_bytes)
                    _check_cancelled(cancel_event, "hud_save")
                    _check_deadline(deadline, "hud_save")
                    hud_path_out = str(out_p)

                if cfg.enable_vlm:
                    vcfg = vlm_config or VLMConfig.from_env()
                    guesses, vlm_tokens = identify_lol_champions(stacked, len(strips), vcfg)
                    backfill_champions(segments, guesses, hud_strip_segment_indices)

    _check_cancelled(cancel_event, "finalize")
    _check_deadline(deadline, "finalize")
    return AnalysisResult(
        source=str(path),
        source_type="local",
        duration_sec=duration,
        game=cfg.game,
        elapsed_sec=round(time.monotonic() - t0, 2),
        vlm_tokens=vlm_tokens,
        hud_image_path=hud_path_out,
        hud_strips_count=hud_strips_count,
        hud_strip_segment_indices=hud_strip_segment_indices,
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
    cancel_event: threading.Event | None = None,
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
        cancel_event=cancel_event,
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
