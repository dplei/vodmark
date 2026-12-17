from __future__ import annotations

import logging
import math
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from vodmark.ffmpeg import DurationProbeError, extract_frame, probe_duration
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
from vodmark.sources.flv import SparseFLV
from vodmark.vlm import VLMConfig, backfill_champions, identify_lol_champions

logger = logging.getLogger(__name__)
diagnostics_logger = logging.getLogger("vodmark.extraction")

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


def _sample_frame(
    path: Path,
    target: int,
    out: Path,
    sparse: SparseFLV | None,
    deadline: float | None,
    timeout_sec: float,
    cancel_event: threading.Event | None,
) -> int | None:
    _check_cancelled(cancel_event, "frame_sampling")
    _check_deadline(deadline, "frame_sampling")
    started = time.monotonic()
    ts = target
    if sparse:
        path = out.with_suffix(".flv")
        actual = sparse.sample(target, path)
        if actual is None:
            diagnostics_logger.info("frame_miss sample=%s target_sec=%d reason=no_keyframe", out.stem, target)
            return None
        ts = actual
    timeout = _remaining_budget(deadline, timeout_sec, "frame_sampling")
    ok = _call_extract_frame(
        path, 0 if sparse else ts, out, timeout_sec=timeout, cancel_event=cancel_event
    )
    _check_cancelled(cancel_event, "frame_sampling")
    _check_deadline(deadline, "frame_sampling")
    if not ok and sparse and target == 0 and time.monotonic() < started + timeout_sec:
        # A tag marked as a keyframe may still be unusable in isolation.
        # Share the first attempt's deadline and keep the replacement's real PTS.
        replacement = sparse.next_keyframe(path)
        remaining = started + timeout_sec - time.monotonic()
        if replacement is not None and remaining > 0:
            _check_cancelled(cancel_event, "frame_sampling")
            timeout = _remaining_budget(deadline, remaining, "frame_sampling")
            out.unlink(missing_ok=True)
            ok = _call_extract_frame(path, 0, out, timeout_sec=timeout, cancel_event=cancel_event)
            _check_cancelled(cancel_event, "frame_sampling")
            _check_deadline(deadline, "frame_sampling")
            ts = replacement
            if ok:
                diagnostics_logger.info("frame_recovered sample=%s target_sec=0 actual_sec=%d", out.stem, ts)
    if not ok:
        diagnostics_logger.info(
            "frame_miss sample=%s target_sec=%d actual_sec=%d reason=ffmpeg_failed", out.stem, target, ts
        )
        return None
    return ts


def _refine_end_time(
    video_path: Path,
    last_ts: int,
    upper_ts: int,
    tmp_dir: Path,
    seg_idx: int,
    ocr: ClockOCR,
    timeout_sec: float,
    *,
    sparse: SparseFLV | None = None,
    prefer_clock: bool = False,
    deadline: float | None = None,
    cancel_event: threading.Event | None = None,
) -> int:
    lo = last_ts
    hi = upper_ts
    for iteration in range(6):
        if hi - lo <= 2:
            break
        mid = (lo + hi) // 2
        frame_path = tmp_dir / f"bin_{seg_idx}_{iteration}.jpg"
        actual = _sample_frame(
            video_path, mid, frame_path, sparse, deadline, timeout_sec, cancel_event
        )
        if actual is None:
            hi = mid
            continue
        if not lo < actual < hi:
            break
        mid = actual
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


def _worker_limit(requested: int, root: Path = Path("/sys/fs/cgroup")) -> int:
    limit = min(requested, os.cpu_count() or 1)
    if hasattr(os, "sched_getaffinity"):
        limit = min(limit, len(os.sched_getaffinity(0)))
    try:
        if (root / "cpu.max").is_file():
            quota, period = (root / "cpu.max").read_text().split()
        else:
            quota = (root / "cpu/cpu.cfs_quota_us").read_text()
            period = (root / "cpu/cpu.cfs_period_us").read_text()
        if quota != "max" and int(quota) > 0 and int(period) > 0:
            limit = min(limit, int(quota) // int(period))
    except (OSError, ValueError):
        pass
    return max(1, limit)


def _coarse_scan(
    path: Path,
    duration: int,
    cfg: PipelineConfig,
    tmp_dir: Path,
    ocr: ClockOCR,
    deadline: float | None,
    cancel_event: threading.Event | None,
    sparse: SparseFLV | None,
    result: AnalysisResult,
) -> tuple[list[FrameObservation], dict[int, Path]]:
    workers = _worker_limit(cfg.max_workers)
    observations = []
    frames = {}
    seen = set()
    stats_lock = threading.Lock()
    failures = 0
    step = cfg.coarse_step_sec
    targets = range(0, duration, step)
    result.planned_samples = len(targets)
    result.effective_step_sec = step
    timings = result.stage_timings
    timings["frame_extraction"] = timings["ocr"] = 0.0

    def grab(target: int) -> tuple[int, Path] | None:
        out = tmp_dir / f"f_{target}.jpg"
        start = time.monotonic()
        try:
            ts = _sample_frame(path, target, out, sparse, deadline, cfg.frame_timeout_sec, cancel_event)
        finally:
            with stats_lock:
                result.attempted_samples += 1
                timings["frame_extraction"] += time.monotonic() - start
        return (ts, out) if ts is not None else None

    if not targets:
        return [], {}

    # Probe both ends first. Recompute affordable spacing after each batch,
    # counting serial OCR as well as parallel decoding against the budget.
    pending = [targets[0], targets[-1]] if len(targets) > 1 else list(targets)
    cursor = 0
    started = time.monotonic()
    timeout_reason = "coarse_scan_timeout"
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            while pending or cursor + step < targets[-1]:
                _check_cancelled(cancel_event, "coarse_scan")
                _check_deadline(deadline, "coarse_scan")
                if not pending:
                    if deadline is not None:
                        now = time.monotonic()
                        cost = max(1e-6, (now - started) / result.attempted_samples)
                        slots = int((deadline - now) / (cost * 1.15))
                        if slots < 1:
                            result.mark_partial("coarse_budget_exhausted")
                            break
                        span = targets[-1] - cursor
                        step = max(step, math.ceil(span / (slots + 1)))
                        result.adaptive = step > cfg.coarse_step_sec
                        result.effective_step_sec = step
                    stop = min(targets[-1], cursor + (workers + 1) * step)
                    pending = list(range(cursor + step, stop, step))
                    cursor = pending[-1]
                batch, pending = pending[:workers], pending[workers:]
                for item in pool.map(grab, batch):
                    _check_cancelled(cancel_event, "coarse_scan")
                    _check_deadline(deadline, "coarse_scan")
                    if item is None:
                        result.mark_partial("coarse_frame_failed")
                        failures += 1
                        if failures >= _MAX_CONSECUTIVE_COARSE_FAILURES:
                            logger.warning("Coarse scan circuit breaker tripped after %d failures", failures)
                            result.mark_partial("coarse_circuit_breaker")
                            return observations, frames
                        continue
                    failures = 0
                    ts, frame = item
                    if ts in seen:
                        result.mark_partial("coarse_duplicate_timestamp")
                        continue
                    seen.add(ts)
                    timeout_reason = "coarse_ocr_timeout"
                    ocr_start = time.monotonic()
                    try:
                        with Image.open(frame) as img:
                            hud = is_lol_hud_present(img)
                            clock = _read_clock_with_budget(
                                ocr, crop_normalized(img, TOP_RIGHT_CLOCK_ROI), deadline, "clock_ocr"
                            )
                    finally:
                        timings["ocr"] += time.monotonic() - ocr_start
                    timeout_reason = "coarse_scan_timeout"
                    if hud:
                        frames[ts] = frame
                    observations.append(FrameObservation(ts, clock[0] if clock else None, hud))
        except ExtractionTimeoutError as exc:
            _check_cancelled(cancel_event, "coarse_scan")
            if not observations:
                result.mark_partial(timeout_reason)
                raise ExtractionTimeoutError(
                    f"extract_budget_exhausted: {exc}"
                ) from exc
            result.mark_partial(timeout_reason)
    return observations, frames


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

    if not isinstance(duration, int) or isinstance(duration, bool) or duration <= 0:
        raise DurationProbeError(f"duration_probe_failed: non-positive duration {duration!r}")

    result = AnalysisResult(source=str(path), source_type="local", duration_sec=duration, game=cfg.game)
    timings = result.stage_timings
    timings["probe"] = round(time.monotonic() - t0, 3)
    if duration < cfg.min_duration_sec:
        result.skipped = True
        result.skip_reason = f"duration_below_threshold ({duration}s < {cfg.min_duration_sec}s)"
        result.elapsed_sec = round(time.monotonic() - t0, 2)
        return result

    _check_cancelled(cancel_event, "ocr_init")
    _check_deadline(deadline, "ocr_init")
    ocr = ocr_backend or RapidClockOCR()
    # ONNX inference cannot be interrupted once started. Keep a separate
    # margin for its overrun, cached HUD assembly and HTTP serialization.
    reserve = min(8.0, cfg.total_timeout_sec * 0.2)
    scan_deadline = deadline - reserve if deadline is not None else None
    finish_deadline = deadline - reserve * 5 / 8 if deadline is not None else None
    sparse, sparse_fallback_reason = SparseFLV.open_with_reason(path, duration)
    result.sparse_flv = sparse is not None
    result.sparse_fallback_reason = sparse_fallback_reason

    with tempfile.TemporaryDirectory(prefix="vodmark_") as tmp:
        tmp_dir = Path(tmp)
        scan_start = time.monotonic()
        observations, coarse_in_game_frames = _coarse_scan(
            path, duration, cfg, tmp_dir, ocr, scan_deadline, cancel_event, sparse, result
        )
        timings["coarse_scan"] = time.monotonic() - scan_start
        result.successful_samples = len(observations)
        observations.sort(key=lambda obs: obs.ts)
        _check_cancelled(cancel_event, "coarse_scan")
        if result.successful_samples == 0 and result.partial:
            reasons = ",".join(result.partial_reasons) or "unknown"
            raise ExtractionTimeoutError(
                f"extract_budget_exhausted: no successful coarse samples ({reasons})."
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

        if deadline is not None and time.monotonic() >= deadline:
            if segments:
                result.mark_partial("coarse_scan_timeout")
            else:
                raise ExtractionTimeoutError("Extraction timed out during coarse_scan.")

        refine_start = time.monotonic()
        # 4. Binary search refinement for each match's end timestamp
        for seg in segments:
            _check_cancelled(cancel_event, "binary_search_refinement")
            try:
                upper = min(duration - 1, seg.end_sec + result.effective_step_sec)
                seg.end_sec = _refine_end_time(
                    path,
                    seg.end_sec,
                    upper,
                    tmp_dir,
                    seg.index,
                    ocr,
                    cfg.frame_timeout_sec,
                    sparse=sparse,
                    prefer_clock=(seg.detection_method == "clock_ocr"),
                    deadline=finish_deadline,
                    cancel_event=cancel_event,
                )
            except ExtractionTimeoutError:
                result.mark_partial("refinement_timeout")
                break
            seg.continues_to_next_part = (duration - seg.end_sec) <= 15

        hud_start = time.monotonic()
        timings["refinement"] = hud_start - refine_start
        # 5. Crop 1080p HUD strips (validated) & optionally identify champions in 1 VLM call
        hud_path_out: str | None = None
        hud_strips_count = 0
        hud_strip_segment_indices: list[int] = []
        vlm_tokens: dict[str, int] | None = None

        timings["hud"] = 0.0
        if segments and (cfg.enable_vlm or cfg.save_hud_path):
            strips: list[Image.Image] = []
            for seg in segments:
                _check_cancelled(cancel_event, "hud_extraction")
                if deadline is not None and time.monotonic() >= deadline:
                    result.mark_partial("hud_timeout")
                    break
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
                    frame_path = tmp_dir / f"hud_{seg.index}_{attempt_idx}.jpg"
                    try:
                        actual = _sample_frame(
                            path, cand_ts, frame_path, sparse, finish_deadline,
                            cfg.frame_timeout_sec, cancel_event,
                        )
                    except ExtractionTimeoutError:
                        result.mark_partial("hud_timeout")
                        break
                    if actual is None or not seg.start_sec <= actual <= seg.end_sec:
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
                    _check_cancelled(cancel_event, "hud_save")
                    if deadline is not None and time.monotonic() >= deadline:
                        result.mark_partial("hud_timeout")
                        hud_strips_count = 0
                        hud_strip_segment_indices = []
                    else:
                        out_p = Path(cfg.save_hud_path).expanduser().resolve()
                        save_compact_hud_jpeg(stacked, out_p, max_bytes=cfg.max_hud_bytes)
                        _check_cancelled(cancel_event, "hud_save")
                        if deadline is not None and time.monotonic() >= deadline:
                            result.mark_partial("hud_save_timeout")
                        hud_path_out = str(out_p)

            timings["hud"] = time.monotonic() - hud_start
            if strips and cfg.enable_vlm:
                _check_cancelled(cancel_event, "vlm")
                if deadline is not None and time.monotonic() >= deadline:
                    result.mark_partial("hud_timeout")
                else:
                    vcfg = vlm_config or VLMConfig.from_env()
                    guesses, vlm_tokens = identify_lol_champions(stacked, len(strips), vcfg)
                    backfill_champions(segments, guesses, hud_strip_segment_indices)

    _check_cancelled(cancel_event, "finalize")
    if deadline is not None and time.monotonic() >= deadline:
        if segments:
            result.mark_partial("finalize_timeout")
        else:
            raise ExtractionTimeoutError("Extraction timed out during finalize.")
    result.elapsed_sec = round(time.monotonic() - t0, 2)
    result.stage_timings = {k: round(v, 3) for k, v in timings.items()}
    result.vlm_tokens = vlm_tokens
    result.hud_image_path = hud_path_out
    result.hud_strips_count = hud_strips_count
    result.hud_strip_segment_indices = hud_strip_segment_indices
    result.segments = segments
    return result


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
