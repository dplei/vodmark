from __future__ import annotations

import json
import logging
import math
import os
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from vodmark.models import ExtractionCancelledError, ExtractionTimeoutError
from vodmark.sources.flv import scan_flv_timing

__all__ = [
    "DurationProbeError",
    "ExtractionCancelledError",
    "ExtractionTimeoutError",
    "extract_frame",
    "probe_duration",
    "terminate_active_subprocesses",
]

logger = logging.getLogger(__name__)
diagnostics_logger = logging.getLogger("vodmark.extraction")


class DurationProbeError(RuntimeError):
    """Raised when video duration cannot be reliably determined."""

_ACTIVE_PROCS_LOCK = threading.Lock()
_ACTIVE_PROCS: set[subprocess.Popen[Any]] = set()
_CANCEL_POLL_INTERVAL_SEC = 0.05


def _require_binary(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise RuntimeError(f"Required binary '{name}' not found in PATH.")
    return path


def _kill_process_group(proc: subprocess.Popen[Any]) -> None:
    """Terminate the spawned process group on POSIX (falling back to proc.kill)."""
    if os.name == "posix" and proc.pid > 0:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
    try:
        proc.kill()
    except OSError:
        pass


def terminate_active_subprocesses() -> int:
    """Terminate process groups of all active ffmpeg/ffprobe subprocesses."""
    with _ACTIVE_PROCS_LOCK:
        procs = list(_ACTIVE_PROCS)
    for proc in procs:
        _kill_process_group(proc)
    return len(procs)


def _reap_process(proc: subprocess.Popen[Any]) -> None:
    """Kill proc's process group and reap it to avoid zombie processes."""
    _kill_process_group(proc)
    try:
        proc.communicate(timeout=2.0)
    except Exception:
        try:
            proc.wait(timeout=1.0)
        except Exception:
            pass


def _wait_process(
    proc: subprocess.Popen[Any],
    *,
    timeout_sec: float,
    cancel_event: threading.Event | None,
    label: str,
) -> tuple[Any, Any]:
    """Wait for proc with short-interval cancel_event polling."""
    if cancel_event is None:
        return proc.communicate(timeout=timeout_sec)

    deadline = (time.monotonic() + timeout_sec) if timeout_sec is not None else None
    while True:
        if cancel_event.is_set():
            _reap_process(proc)
            raise ExtractionCancelledError(f"{label} cancelled during execution.")
        step = _CANCEL_POLL_INTERVAL_SEC
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(getattr(proc, "args", label), timeout_sec)
            step = min(step, remaining)
        try:
            return proc.communicate(timeout=step)
        except subprocess.TimeoutExpired:
            if cancel_event.is_set():
                _reap_process(proc)
                raise ExtractionCancelledError(f"{label} cancelled during execution.")
            if deadline is not None and time.monotonic() >= deadline:
                raise


def _register_or_cancel(
    proc: subprocess.Popen[Any],
    cancel_event: threading.Event | None,
) -> bool:
    """Register proc under _ACTIVE_PROCS_LOCK unless cancel_event is already set.

    Returns True if registered, False if cancelled (proc killed and reaped).
    """
    with _ACTIVE_PROCS_LOCK:
        if cancel_event is not None and cancel_event.is_set():
            _reap_process(proc)
            return False
        _ACTIVE_PROCS.add(proc)
        return True


def _parse_finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _require_positive_int_duration(duration: float, detail: str) -> int:
    if not math.isfinite(duration) or duration <= 0 or int(duration) <= 0:
        raise DurationProbeError(f"duration_probe_failed: {detail}")
    return int(duration)


def _resolve_flv_duration(
    path: Path,
    *,
    reported_duration: float | None,
    reported_start: float | None,
    raw_duration: Any,
    raw_start: Any,
    probe_error: str | None,
    cancel_event: threading.Event | None,
    deadline: float | None,
) -> int:
    scan = scan_flv_timing(path, cancel_event=cancel_event, deadline=deadline)
    probe_valid = (
        probe_error is None
        and reported_duration is not None
        and math.isfinite(reported_duration)
        and reported_duration > 0
    )

    if not probe_valid:
        recovery_span = (
            scan.media_span_sec
            if scan.media_span_sec is not None and scan.media_span_sec > 0
            else scan.span_sec
        )
        if recovery_span is not None and int(recovery_span) > 0:
            # ponytail: a 4x bitrate ratio only rejects mid-file clock resets that leave
            # under ~25% of the content; bounded head/tail reads cannot see earlier resets.
            if not scan.full_coverage:
                if (
                    scan.media_span_sec is not None
                    and scan.media_last_ts_ms is not None
                    and scan.media_first_ts_ms is not None
                ):
                    span_ms = scan.media_last_ts_ms - scan.media_first_ts_ms
                elif scan.last_ts_ms is not None and scan.first_ts_ms is not None:
                    span_ms = scan.last_ts_ms - scan.first_ts_ms
                else:
                    span_ms = int(recovery_span * 1000)
                implied_rate = (
                    (scan.file_size / span_ms)
                    if scan.file_size is not None and span_ms > 0
                    else None
                )
                if (
                    scan.ref_bytes_per_ms is None
                    or scan.ref_bytes_per_ms <= 0
                    or implied_rate is None
                    or implied_rate > scan.ref_bytes_per_ms * 4.0
                ):
                    detail = probe_error or f"invalid ffprobe duration {raw_duration!r}"
                    raise DurationProbeError(
                        f"duration_probe_failed: {detail}; flv_scan=implausible_span"
                    )
            logger.warning(
                "duration_recovered_from=flv_bounded_scan reported=%r start_time=%r recovered_sec=%.3f",
                raw_duration,
                raw_start,
                recovery_span,
            )
            return int(recovery_span)
        detail = probe_error or f"invalid ffprobe duration {raw_duration!r}"
        raise DurationProbeError(
            f"duration_probe_failed: {detail}; flv_scan={scan.anomaly or 'unavailable'}"
        )

    assert reported_duration is not None
    if scan.span_sec is not None:
        scan_span = scan.span_sec
        tol = min(10.0, max(2.0, 0.01 * max(reported_duration, scan_span)))
        if abs(reported_duration - scan_span) <= tol:
            return _require_positive_int_duration(
                reported_duration, f"non-positive duration {reported_duration!r}"
            )
        scan_end = (scan.last_ts_ms / 1000.0) if scan.last_ts_ms is not None else None
        if reported_start is not None and 0 < reported_start < reported_duration:
            end_tol = max(2.0, min(10.0, reported_start / 2.0))
            if (scan_end is not None and abs(reported_duration - scan_end) <= end_tol) or abs(
                (reported_duration - reported_start) - scan_span
            ) <= tol:
                adjusted = reported_duration - max(reported_start or 0.0, 0.0)
                return _require_positive_int_duration(
                    adjusted, f"non-positive adjusted duration {adjusted!r}"
                )
        elif scan.first_ts_ms is not None and scan.first_ts_ms > 0 and scan_end is not None:
            end_tol = max(2.0, min(10.0, (scan.first_ts_ms / 1000.0) / 2.0))
            if abs(reported_duration - scan_end) <= end_tol:
                adjusted = reported_duration - max(reported_start or 0.0, 0.0)
                return _require_positive_int_duration(
                    adjusted, f"non-positive adjusted duration {adjusted!r}"
                )
        raise DurationProbeError(
            f"duration_probe_failed: conflict between ffprobe ({reported_duration:.3f}s) "
            f"and flv bounded scan ({scan_span:.3f}s)"
        )

    if scan.anomaly == "single_timestamp" and scan.last_ts_ms is not None:
        if reported_start is not None and 0 < reported_start < reported_duration:
            end = scan.last_ts_ms / 1000.0
            if abs(reported_duration - end) < min(1.0, reported_start / 2.0):
                return _require_positive_int_duration(
                    reported_duration - reported_start,
                    f"non-positive adjusted duration {reported_duration - reported_start!r}",
                )
        return _require_positive_int_duration(
            reported_duration, f"non-positive duration {reported_duration!r}"
        )

    raise DurationProbeError(
        f"duration_probe_failed: flv bounded scan anomaly={scan.anomaly!r} "
        f"(ffprobe={reported_duration:.3f}s)"
    )


def probe_duration(
    video_path: str | Path,
    timeout_sec: float = 10.0,
    *,
    cancel_event: threading.Event | None = None,
) -> int:
    """Return video duration in whole seconds via ffprobe (with bounded FLV recovery)."""
    if cancel_event is not None and cancel_event.is_set():
        raise ExtractionCancelledError("ffprobe cancelled before start.")
    deadline = (time.monotonic() + timeout_sec) if timeout_sec > 0 else None
    ffprobe = _require_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=start_time,duration",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    if not _register_or_cancel(proc, cancel_event):
        raise ExtractionCancelledError("ffprobe cancelled during startup.")
    try:
        try:
            stdout, stderr = _wait_process(
                proc,
                timeout_sec=timeout_sec,
                cancel_event=cancel_event,
                label="ffprobe",
            )
        except subprocess.TimeoutExpired as exc:
            _reap_process(proc)
            raise RuntimeError(f"ffprobe timed out after {timeout_sec}s: {video_path}") from exc
    finally:
        with _ACTIVE_PROCS_LOCK:
            _ACTIVE_PROCS.discard(proc)

    if cancel_event is not None and cancel_event.is_set():
        raise ExtractionCancelledError("ffprobe cancelled during execution.")

    path = Path(video_path)
    is_flv = path.suffix.lower() == ".flv"

    probe_error: str | None = None
    raw_duration: Any = None
    raw_start: Any = None
    reported_duration: float | None = None
    reported_start: float | None = None

    if proc.returncode != 0:
        probe_error = f"ffprobe failed ({proc.returncode}): {(stderr or '').strip()}"
    else:
        try:
            info = json.loads(stdout)["format"]
            if not isinstance(info, dict):
                raise TypeError("format entry is not a dict")
            raw_duration = info.get("duration")
            raw_start = info.get("start_time")
            reported_duration = _parse_finite_float(raw_duration)
            reported_start = _parse_finite_float(raw_start)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            probe_error = f"Unexpected ffprobe duration output: {stdout!r}"

    if is_flv:
        return _resolve_flv_duration(
            path,
            reported_duration=reported_duration,
            reported_start=reported_start,
            raw_duration=raw_duration,
            raw_start=raw_start,
            probe_error=probe_error,
            cancel_event=cancel_event,
            deadline=deadline,
        )

    if probe_error is not None:
        raise DurationProbeError(f"duration_probe_failed: {probe_error}")
    if reported_duration is None:
        raise DurationProbeError(
            f"duration_probe_failed: invalid ffprobe duration {raw_duration!r}"
        )
    return _require_positive_int_duration(
        reported_duration, f"non-positive ffprobe duration {raw_duration!r}"
    )


def extract_frame(
    video_path: str | Path,
    timestamp_sec: int,
    out_path: str | Path,
    timeout_sec: float = 10.0,
    *,
    cancel_event: threading.Event | None = None,
) -> bool:
    """Extract a single keyframe at timestamp_sec safely (-nostdin + DEVNULL + timeout)."""
    if cancel_event is not None and cancel_event.is_set():
        return False
    ffmpeg = _require_binary("ffmpeg")
    cmd = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-threads", "1",
        "-filter_threads", "1",
        "-ss",
        str(max(0, timestamp_sec)),
        "-i",
        str(video_path),
        "-threads", "1",
        "-frames:v",
        "1",
        "-q:v",
        "2",
        str(out_path),
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    if not _register_or_cancel(proc, cancel_event):
        raise ExtractionCancelledError("ffmpeg cancelled during startup.")
    try:
        try:
            _, stderr = _wait_process(
                proc,
                timeout_sec=timeout_sec,
                cancel_event=cancel_event,
                label="ffmpeg",
            )
        except subprocess.TimeoutExpired:
            _reap_process(proc)
            diagnostics_logger.info("ffmpeg_failure sample=%s timeout_sec=%.3f", Path(out_path).stem, timeout_sec)
            return False
    finally:
        with _ACTIVE_PROCS_LOCK:
            _ACTIVE_PROCS.discard(proc)
    if cancel_event is not None and cancel_event.is_set():
        raise ExtractionCancelledError("ffmpeg cancelled during execution.")
    output = Path(out_path)
    if proc.returncode == 0 and output.is_file() and output.stat().st_size:
        return True
    detail = (stderr or b"")[:512].decode("utf-8", errors="replace")
    detail = detail.replace(str(video_path), "<input>").replace(str(out_path), "<output>")
    diagnostics_logger.info(
        "ffmpeg_failure sample=%s exit=%s detail=%r", output.stem, proc.returncode, detail or "no frame"
    )
    return False
