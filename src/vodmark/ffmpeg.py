from __future__ import annotations

from contextlib import contextmanager
import errno
import fcntl
import json
import logging
import math
import os
import shutil
import signal
import stat
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Iterator

from vodmark.models import ExtractionCancelledError, ExtractionTimeoutError

__all__ = [
    "DurationProbeError",
    "ExtractionCancelledError",
    "ExtractionTimeoutError",
    "PathNotAllowedError",
    "PinnedMediaInput",
    "VideoNotFoundError",
    "detect_safe_container",
    "extract_frame",
    "open_pinned_media",
    "probe_duration",
    "resolve_allowed_root",
    "terminate_active_subprocesses",
    "terminate_subprocesses_for_cancel",
]

logger = logging.getLogger(__name__)
diagnostics_logger = logging.getLogger("vodmark.extraction")


class DurationProbeError(RuntimeError):
    """Raised when video duration cannot be reliably determined."""


class PathNotAllowedError(ValueError):
    """Raised when a requested path escapes allowed_dir or is not a regular file."""


class VideoNotFoundError(FileNotFoundError):
    """Raised when a requested video file does not exist."""


_ACTIVE_PROCS_LOCK = threading.Lock()
_ACTIVE_PROCS: set[subprocess.Popen[Any]] = set()
_ACTIVE_PROCS_BY_CANCEL: dict[int, set[subprocess.Popen[Any]]] = {}
_CANCEL_POLL_INTERVAL_SEC = 0.05
_HAS_PROC_SELF_FD = os.path.isdir("/proc/self/fd")

_SAFE_MP4_BOXES = frozenset({b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot"})
_ASF_GUID = b"\x30\x26\xb2\x75\x8e\x66\xcf\x11\xa6\xd9\x00\xaa\x00\x62\xce\x6c"


def detect_safe_container(head: bytes) -> str | None:
    """Identify a self-contained local video container demuxer from magic bytes, or None."""
    if len(head) >= 4 and head[:3] == b"FLV" and head[3] == 1:
        return "flv"
    if len(head) >= 8 and head[4:8] in _SAFE_MP4_BOXES:
        return "mov"
    if len(head) >= 4 and head[:4] == b"\x1a\x45\xdf\xa3":
        return "matroska"
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return "avi"
    if len(head) >= 4 and head[:4] == b"OggS":
        return "ogg"
    if len(head) >= 16 and head[:16] == _ASF_GUID:
        return "asf"
    if len(head) >= 377 and head[0] == 0x47 and head[188] == 0x47 and head[376] == 0x47:
        return "mpegts"
    if len(head) >= 389 and head[4] == 0x47 and head[196] == 0x47 and head[388] == 0x47:
        return "mpegts"
    return None


def _open_root_nofollow(
    allowed_root: Path,
    *,
    expected_root_id: tuple[int, int] | None = None,
) -> int:
    """Open canonical allowed_root from '/' with O_NOFOLLOW on every component and verify (dev, ino)."""
    cloexec = getattr(os, "O_CLOEXEC", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    o_dir = getattr(os, "O_DIRECTORY", 0)

    parts = allowed_root.parts
    if not parts or parts[0] != os.sep:
        raise PathNotAllowedError("allowed_dir must be absolute")

    try:
        cur_fd = os.open(os.sep, os.O_RDONLY | o_dir | cloexec)
    except OSError as exc:
        raise PathNotAllowedError("allowed_dir unavailable") from exc

    try:
        for part in parts[1:]:
            try:
                next_fd = os.open(part, os.O_RDONLY | o_dir | nofollow | cloexec, dir_fd=cur_fd)
            except OSError as exc:
                raise PathNotAllowedError("allowed_dir unavailable") from exc
            old_fd = cur_fd
            cur_fd = next_fd
            os.close(old_fd)

        try:
            st = os.fstat(cur_fd)
        except OSError as exc:
            raise PathNotAllowedError("allowed_dir unavailable") from exc

        if not stat.S_ISDIR(st.st_mode):
            raise PathNotAllowedError("allowed_dir is not a directory")
        if expected_root_id is not None and (st.st_dev, st.st_ino) != expected_root_id:
            raise PathNotAllowedError("allowed_dir identity changed")
        return cur_fd
    except Exception:
        try:
            os.close(cur_fd)
        except OSError:
            pass
        raise


def resolve_allowed_root(allowed_dir: str | Path) -> tuple[Path, tuple[int, int]]:
    """Resolve allowed_dir once at startup and freeze its canonical path and (dev, ino) identity."""
    try:
        resolved = Path(allowed_dir).expanduser().resolve(strict=True)
    except (OSError, ValueError, RuntimeError) as exc:
        raise PathNotAllowedError("allowed_dir unavailable") from exc

    root_fd = _open_root_nofollow(resolved)
    try:
        st = os.fstat(root_fd)
        if not stat.S_ISDIR(st.st_mode):
            raise PathNotAllowedError("allowed_dir is not a directory")
        return resolved, (st.st_dev, st.st_ino)
    finally:
        os.close(root_fd)


def _open_rel_nofollow(
    allowed_root: Path,
    rel_parts: tuple[str, ...],
    *,
    expected_root_id: tuple[int, int] | None = None,
) -> int:
    """Open rel_parts relative to allowed_root with O_NOFOLLOW on every component."""
    cloexec = getattr(os, "O_CLOEXEC", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    nonblock = getattr(os, "O_NONBLOCK", 0)
    o_dir = getattr(os, "O_DIRECTORY", 0)

    cur_fd = _open_root_nofollow(allowed_root, expected_root_id=expected_root_id)

    try:
        for part in rel_parts[:-1]:
            try:
                next_fd = os.open(part, os.O_RDONLY | o_dir | nofollow | cloexec, dir_fd=cur_fd)
            except OSError as exc:
                if exc.errno in (errno.ENOENT, errno.ENOTDIR):
                    raise VideoNotFoundError("video file not found") from exc
                raise PathNotAllowedError("path component not allowed") from exc
            old_fd = cur_fd
            cur_fd = next_fd
            os.close(old_fd)

        try:
            fd = os.open(
                rel_parts[-1],
                os.O_RDONLY | nofollow | nonblock | cloexec,
                dir_fd=cur_fd,
            )
        except OSError as exc:
            if exc.errno in (errno.ENOENT, errno.ENOTDIR):
                raise VideoNotFoundError("video file not found") from exc
            raise PathNotAllowedError("target path not allowed") from exc
    finally:
        os.close(cur_fd)

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PathNotAllowedError("target is not a regular file")
        if nonblock:
            try:
                flags = fcntl.fcntl(fd, fcntl.F_GETFL)
                fcntl.fcntl(fd, fcntl.F_SETFL, flags & ~nonblock)
            except OSError:
                pass
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        raise
    return fd


class PinnedMediaInput:
    """A pinned regular-file descriptor verified inside allowed_dir (anti-escape & anti-race)."""

    def __init__(
        self,
        *,
        fd: int,
        allowed_dir: Path,
        rel_parts: tuple[str, ...],
        dev: int,
        ino: int,
        size: int,
        suffix: str,
        root_id: tuple[int, int] | None = None,
    ) -> None:
        self.fd = fd
        self.allowed_dir = allowed_dir
        self.rel_parts = rel_parts
        self.dev = dev
        self.ino = ino
        self.size = size
        self.suffix = suffix
        self.root_id = root_id
        self._lock = threading.Lock()
        self._closed = False

    def __enter__(self) -> "PinnedMediaInput":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                os.close(self.fd)
            except OSError:
                pass

    def pread(self, size: int, offset: int) -> bytes:
        if self._closed:
            raise ValueError("PinnedMediaInput is closed")
        if size <= 0:
            return b""
        chunks: list[bytes] = []
        remaining = size
        pos = max(0, offset)
        while remaining > 0:
            chunk = os.pread(self.fd, remaining, pos)
            if not chunk:
                break
            chunks.append(chunk)
            pos += len(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def container_format(self) -> str | None:
        return detect_safe_container(self.pread(512, 0))

    @contextmanager
    def open_subprocess_fd(self) -> Iterator[tuple[int, str]]:
        """Yield (fd, fd_path) for an ffmpeg/ffprobe subprocess without copying the file.

        On Linux, opens /proc/self/fd/<fd> for an independent file offset even if unlinked.
        On macOS, re-opens via openat(O_NOFOLLOW) and verifies (dev, ino) match for parallel
        workers, falling back to serialized access on the pinned fd if the path was unlinked.
        """
        if self._closed:
            raise ValueError("PinnedMediaInput is closed")

        if _HAS_PROC_SELF_FD:
            try:
                child_fd = os.open(f"/proc/self/fd/{self.fd}", os.O_RDONLY)
            except OSError:
                child_fd = -1
            if child_fd >= 0:
                try:
                    yield child_fd, f"/proc/self/fd/{child_fd}"
                finally:
                    try:
                        os.close(child_fd)
                    except OSError:
                        pass
                return

        independent_fd: int | None = None
        try:
            cand_fd = _open_rel_nofollow(
                self.allowed_dir, self.rel_parts, expected_root_id=self.root_id
            )
            st = os.fstat(cand_fd)
            if st.st_dev == self.dev and st.st_ino == self.ino and stat.S_ISREG(st.st_mode):
                independent_fd = cand_fd
            else:
                os.close(cand_fd)
        except (OSError, PathNotAllowedError, VideoNotFoundError):
            pass

        if independent_fd is not None:
            try:
                yield independent_fd, f"/dev/fd/{independent_fd}"
            finally:
                try:
                    os.close(independent_fd)
                except OSError:
                    pass
            return

        with self._lock:
            os.lseek(self.fd, 0, os.SEEK_SET)
            yield self.fd, f"/dev/fd/{self.fd}"


def open_pinned_media(
    raw_path: str,
    allowed_dir: Path,
    *,
    expected_root_id: tuple[int, int] | None = None,
) -> PinnedMediaInput:
    """Resolve symlinks, enforce allowed_dir containment, and pin a regular-file fd."""
    if not isinstance(raw_path, str) or not raw_path or "\x00" in raw_path:
        raise PathNotAllowedError("invalid video_path")
    if not os.path.isabs(raw_path):
        raise PathNotAllowedError("video_path must be absolute")

    if expected_root_id is not None:
        allowed_root = allowed_dir
        root_id = expected_root_id
    else:
        allowed_root, root_id = resolve_allowed_root(allowed_dir)

    try:
        resolved = Path(raw_path).resolve(strict=False)
    except (OSError, ValueError, RuntimeError) as exc:
        raise PathNotAllowedError("invalid video_path") from exc

    if not resolved.is_relative_to(allowed_root):
        raise PathNotAllowedError("video_path outside allowed_dir")

    rel = resolved.relative_to(allowed_root)
    if not rel.parts:
        raise PathNotAllowedError("video_path is a directory")

    fd = _open_rel_nofollow(allowed_root, rel.parts, expected_root_id=root_id)
    st = os.fstat(fd)
    return PinnedMediaInput(
        fd=fd,
        allowed_dir=allowed_root,
        rel_parts=rel.parts,
        dev=st.st_dev,
        ino=st.st_ino,
        size=st.st_size,
        suffix=Path(rel.parts[-1]).suffix,
        root_id=root_id,
    )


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
    """Terminate process groups of all active ffmpeg/ffprobe subprocesses (shutdown only)."""
    with _ACTIVE_PROCS_LOCK:
        procs = list(_ACTIVE_PROCS)
    for proc in procs:
        _kill_process_group(proc)
    return len(procs)


def terminate_subprocesses_for_cancel(cancel_event: threading.Event) -> int:
    """Terminate process groups belonging ONLY to the given per-request cancel_event."""
    key = id(cancel_event)
    with _ACTIVE_PROCS_LOCK:
        procs = list(_ACTIVE_PROCS_BY_CANCEL.get(key, ()))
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
            res = proc.communicate(timeout=step)
            if cancel_event.is_set():
                raise ExtractionCancelledError(f"{label} cancelled during execution.")
            return res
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
        if cancel_event is not None:
            _ACTIVE_PROCS_BY_CANCEL.setdefault(id(cancel_event), set()).add(proc)
        return True


def _unregister_proc(
    proc: subprocess.Popen[Any],
    cancel_event: threading.Event | None,
) -> None:
    with _ACTIVE_PROCS_LOCK:
        _ACTIVE_PROCS.discard(proc)
        if cancel_event is not None:
            key = id(cancel_event)
            bucket = _ACTIVE_PROCS_BY_CANCEL.get(key)
            if bucket is not None:
                bucket.discard(proc)
                if not bucket:
                    _ACTIVE_PROCS_BY_CANCEL.pop(key, None)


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
    path: Path | PinnedMediaInput,
    *,
    reported_duration: float | None,
    reported_start: float | None,
    raw_duration: Any,
    raw_start: Any,
    probe_error: str | None,
    cancel_event: threading.Event | None,
    deadline: float | None,
) -> int:
    from vodmark.sources.flv import scan_flv_timing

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
    video_path: str | Path | PinnedMediaInput,
    timeout_sec: float = 10.0,
    *,
    cancel_event: threading.Event | None = None,
) -> int:
    """Return video duration in whole seconds via ffprobe (with bounded FLV recovery)."""
    if cancel_event is not None and cancel_event.is_set():
        raise ExtractionCancelledError("ffprobe cancelled before start.")
    deadline = (time.monotonic() + timeout_sec) if timeout_sec > 0 else None
    ffprobe = _require_binary("ffprobe")

    if isinstance(video_path, PinnedMediaInput):
        container_fmt = video_path.container_format()
        if container_fmt is None:
            raise DurationProbeError("duration_probe_failed: unsupported_or_unsafe_container")
        with video_path.open_subprocess_fd() as (child_fd, fd_path):
            cmd = [
                ffprobe,
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-f",
                container_fmt,
                "-show_entries",
                "format=start_time,duration",
                "-of",
                "json",
                fd_path,
            ]
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
                pass_fds=(child_fd,),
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
                    raise RuntimeError(f"ffprobe timed out after {timeout_sec}s") from exc
            finally:
                _unregister_proc(proc, cancel_event)
        is_flv = container_fmt == "flv"
        flv_target: Path | PinnedMediaInput = video_path
    else:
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
            _unregister_proc(proc, cancel_event)
        flv_target = Path(video_path)
        is_flv = flv_target.suffix.lower() == ".flv"

    if cancel_event is not None and cancel_event.is_set():
        raise ExtractionCancelledError("ffprobe cancelled during execution.")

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
            flv_target,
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
    video_path: str | Path | PinnedMediaInput,
    timestamp_sec: int,
    out_path: str | Path,
    timeout_sec: float = 10.0,
    *,
    cancel_event: threading.Event | None = None,
    restrict_input: bool = False,
    input_format: str | None = None,
) -> bool:
    """Extract a single keyframe at timestamp_sec safely (-nostdin + DEVNULL + timeout)."""
    if cancel_event is not None and cancel_event.is_set():
        return False
    ffmpeg = _require_binary("ffmpeg")

    def _run_ffmpeg(input_arg: str, fmt: str | None, pass_fds: tuple[int, ...] = ()) -> bool:
        cmd = [
            ffmpeg,
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-threads", "1",
            "-filter_threads", "1",
        ]
        if restrict_input or pass_fds:
            cmd.extend(["-protocol_whitelist", "file"])
        cmd.extend(["-ss", str(max(0, timestamp_sec))])
        if fmt is not None:
            cmd.extend(["-f", fmt])
        cmd.extend([
            "-i",
            input_arg,
            "-threads", "1",
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(out_path),
        ])
        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.PIPE,
            "start_new_session": True,
        }
        if pass_fds:
            popen_kwargs["pass_fds"] = pass_fds
        proc = subprocess.Popen(cmd, **popen_kwargs)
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
            _unregister_proc(proc, cancel_event)
        if cancel_event is not None and cancel_event.is_set():
            raise ExtractionCancelledError("ffmpeg cancelled during execution.")
        output = Path(out_path)
        if proc.returncode == 0 and output.is_file() and output.stat().st_size:
            return True
        detail = (stderr or b"")[:512].decode("utf-8", errors="replace")
        detail = detail.replace(input_arg, "<input>").replace(str(out_path), "<output>")
        diagnostics_logger.info(
            "ffmpeg_failure sample=%s exit=%s detail=%r", output.stem, proc.returncode, detail or "no frame"
        )
        return False

    if isinstance(video_path, PinnedMediaInput):
        container_fmt = input_format or video_path.container_format()
        if container_fmt is None:
            return False
        with video_path.open_subprocess_fd() as (child_fd, fd_path):
            return _run_ffmpeg(fd_path, container_fmt, pass_fds=(child_fd,))

    return _run_ffmpeg(str(video_path), input_format)
