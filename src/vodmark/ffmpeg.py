from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def _require_binary(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise RuntimeError(f"Required binary '{name}' not found in PATH.")
    return path


def probe_duration(video_path: str | Path, timeout_sec: float = 10.0) -> int:
    """Return video duration in whole seconds via ffprobe."""
    ffprobe = _require_binary("ffprobe")
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"ffprobe timed out after {timeout_sec}s: {video_path}") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed ({proc.returncode}): {proc.stderr.strip()}")
    try:
        return int(float(proc.stdout.strip()))
    except ValueError as exc:
        raise RuntimeError(f"Unexpected ffprobe duration output: {proc.stdout!r}") from exc


def extract_frame(
    video_path: str | Path,
    timestamp_sec: int,
    out_path: str | Path,
    timeout_sec: float = 10.0,
) -> bool:
    """Extract a single keyframe at timestamp_sec safely (-nostdin + DEVNULL + timeout)."""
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
    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False
    return proc.returncode == 0 and Path(out_path).exists()
