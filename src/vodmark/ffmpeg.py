from __future__ import annotations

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
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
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
        return int(float((stdout or "").strip()))
    except ValueError as exc:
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
        "-ss",
        str(max(0, timestamp_sec)),
        "-i",
        str(video_path),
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
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    if not _register_or_cancel(proc, cancel_event):
        return False
    try:
        try:
            proc.communicate(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            _kill_process_group(proc)
            try:
                proc.communicate(timeout=2.0)
            except Exception:
                pass
            return False
    finally:
        with _ACTIVE_PROCS_LOCK:
            _ACTIVE_PROCS.discard(proc)
    if cancel_event is not None and cancel_event.is_set():
        return False
    return proc.returncode == 0 and Path(out_path).exists()
