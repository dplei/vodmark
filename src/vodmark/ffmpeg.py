from __future__ import annotations

import json
import logging
import os
import shutil
import signal
import subprocess
import threading
from pathlib import Path
from typing import Any

from vodmark.models import ExtractionCancelledError, ExtractionTimeoutError

__all__ = [
    "ExtractionCancelledError",
    "ExtractionTimeoutError",
    "extract_frame",
    "probe_duration",
    "terminate_active_subprocesses",
]

diagnostics_logger = logging.getLogger("vodmark.extraction")

_ACTIVE_PROCS_LOCK = threading.Lock()
_ACTIVE_PROCS: set[subprocess.Popen[Any]] = set()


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


def _register_or_cancel(
    proc: subprocess.Popen[Any],
    cancel_event: threading.Event | None,
) -> bool:
    """Register proc under _ACTIVE_PROCS_LOCK unless cancel_event is already set.

    Returns True if registered, False if cancelled (proc killed and reaped).
    """
    with _ACTIVE_PROCS_LOCK:
        if cancel_event is not None and cancel_event.is_set():
            _kill_process_group(proc)
            try:
                proc.communicate(timeout=2.0)
            except Exception:
                pass
            return False
        _ACTIVE_PROCS.add(proc)
        return True


def _flv_duration(path: Path, start: float, reported: float) -> float:
    # Live splits can retain the stream clock. Only subtract its origin when
    # the final media tag confirms ffprobe returned the absolute end time.
    if not 0 < start < reported:
        return reported
    with path.open("rb") as stream:
        if stream.read(3) != b"FLV" or stream.seek(0, os.SEEK_END) < 28:
            return reported
        stream.seek(-4, os.SEEK_END)
        size = int.from_bytes(stream.read(4), "big")
        if not 11 < size <= stream.tell() - 17:
            return reported
        stream.seek(-size - 4, os.SEEK_END)
        tag = stream.read(11)
    if len(tag) != 11 or tag[0] not in (8, 9) or int.from_bytes(tag[1:4], "big") + 11 != size:
        return reported
    end = int.from_bytes(tag[7:8] + tag[4:7], "big") / 1000
    if abs(reported - end) < min(1.0, start / 2):
        return reported - start
    return reported


def probe_duration(
    video_path: str | Path,
    timeout_sec: float = 10.0,
    *,
    cancel_event: threading.Event | None = None,
) -> int:
    """Return video duration in whole seconds via ffprobe."""
    if cancel_event is not None and cancel_event.is_set():
        raise ExtractionCancelledError("ffprobe cancelled before start.")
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
            stdout, stderr = proc.communicate(timeout=timeout_sec)
        except subprocess.TimeoutExpired as exc:
            _kill_process_group(proc)
            try:
                proc.communicate(timeout=2.0)
            except Exception:
                pass
            raise RuntimeError(f"ffprobe timed out after {timeout_sec}s: {video_path}") from exc
    finally:
        with _ACTIVE_PROCS_LOCK:
            _ACTIVE_PROCS.discard(proc)

    if cancel_event is not None and cancel_event.is_set():
        raise ExtractionCancelledError("ffprobe cancelled during execution.")
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed ({proc.returncode}): {(stderr or '').strip()}")
    try:
        info = json.loads(stdout)["format"]
        duration = float(info["duration"])
        path = Path(video_path)
        if path.suffix.lower() == ".flv" and info.get("start_time") not in (None, "N/A"):
            duration = _flv_duration(path, float(info["start_time"]), duration)
        return int(duration)
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Unexpected ffprobe duration output: {stdout!r}") from exc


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
        return False
    try:
        try:
            _, stderr = proc.communicate(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            _kill_process_group(proc)
            try:
                proc.communicate(timeout=2.0)
            except Exception:
                pass
            diagnostics_logger.info("ffmpeg_failure sample=%s timeout_sec=%.3f", Path(out_path).stem, timeout_sec)
            return False
    finally:
        with _ACTIVE_PROCS_LOCK:
            _ACTIVE_PROCS.discard(proc)
    if cancel_event is not None and cancel_event.is_set():
        return False
    output = Path(out_path)
    if proc.returncode == 0 and output.is_file() and output.stat().st_size:
        return True
    detail = (stderr or b"")[:512].decode("utf-8", errors="replace")
    detail = detail.replace(str(video_path), "<input>").replace(str(out_path), "<output>")
    diagnostics_logger.info(
        "ffmpeg_failure sample=%s exit=%s detail=%r", output.stem, proc.returncode, detail or "no frame"
    )
    return False
