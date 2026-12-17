"""Tests for stage 1B: budget degradation, zero-observation guard, SparseFLV diagnostics, and per-request cancel."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from vodmark import ffmpeg
from vodmark.models import (
    AnalysisResult,
    ExtractionCancelledError,
    ExtractionTimeoutError,
    PipelineConfig,
)
from vodmark.sources import flv, local


class _FakeClockOCR:
    def __init__(self, clock_by_ts: dict[int, int | None]) -> None:
        self._clock_by_ts = clock_by_ts

    def read_clock(self, crop: Image.Image) -> tuple[int, str] | None:
        r, g, _ = crop.convert("RGB").getpixel((0, 0))
        ts = r * 256 + g
        sec = self._clock_by_ts.get(ts)
        if sec is None:
            return None
        return sec, f"{sec // 60:02d}:{sec % 60:02d}"


def _make_frame(out_path: str | Path, ts: int, *, in_game: bool) -> None:
    img = Image.new("RGB", (320, 180), (20, 20, 30))
    r = (ts // 256) % 256
    g = ts % 256
    for x in range(288, 320):
        for y in range(0, 11):
            img.putpixel((x, y), (r, g, 0))
    if in_game:
        for x in range(120, 180):
            for y in range(164, 174):
                img.putpixel((x, y), (20, 200, 30))
    img.save(out_path, format="PNG")


# ---------------------------------------------------------------------------
# A. Preserve existing segments when hitting total deadline after coarse scan
# ---------------------------------------------------------------------------


def test_deadline_hit_during_hud_extraction_preserves_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once >= 1 segment is detected, hitting total deadline in HUD extraction returns partial result."""
    video = tmp_path / "hud_deadline.mp4"
    video.write_bytes(b"placeholder")
    hud_out = tmp_path / "hud.jpg"
    now = 0.0

    clock_by_ts = {360: 60, 420: 120, 480: 180}

    def fake_extract(path: Path, ts: int, out: Path, timeout_sec: float = 10.0) -> bool:
        nonlocal now
        if out.name.startswith("bin_"):
            # Push simulated clock past total deadline (40s) during refinement
            now = 41.0
            return False
        now += 1.0
        _make_frame(out, ts, in_game=False)
        return True

    monkeypatch.setattr(local, "probe_duration", lambda *a, **kw: 900)
    monkeypatch.setattr(local, "extract_frame", fake_extract)
    monkeypatch.setattr(local, "time", type("Clock", (), {"monotonic": lambda: now}))

    result = local.analyze_local_video(
        video,
        config=PipelineConfig(
            coarse_step_sec=60,
            min_duration_sec=600,
            max_workers=1,
            total_timeout_sec=40.0,
            save_hud_path=str(hud_out),
        ),
        ocr_backend=_FakeClockOCR(clock_by_ts),
    )

    assert len(result.segments) == 1
    assert result.partial is True
    assert "hud_timeout" in result.partial_reasons


def test_deadline_hit_during_hud_save_preserves_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hitting total deadline during save_compact_hud_jpeg still preserves segments."""
    video = tmp_path / "hud_save_deadline.mp4"
    video.write_bytes(b"placeholder")
    hud_out = tmp_path / "hud.jpg"
    now = 0.0
    clock_by_ts = {360: 60, 420: 120, 480: 180}

    def fake_extract(path: Path, ts: int, out: Path, timeout_sec: float = 10.0) -> bool:
        nonlocal now
        now += 0.5
        _make_frame(out, ts, in_game=True)
        return True

    real_save = local.save_compact_hud_jpeg

    def slow_save(stacked: Image.Image, out_p: Path, max_bytes: int = 100_000) -> int:
        nonlocal now
        size = real_save(stacked, out_p, max_bytes=max_bytes)
        now = 41.0
        return size

    monkeypatch.setattr(local, "probe_duration", lambda *a, **kw: 900)
    monkeypatch.setattr(local, "extract_frame", fake_extract)
    monkeypatch.setattr(local, "save_compact_hud_jpeg", slow_save)
    monkeypatch.setattr(local, "time", type("Clock", (), {"monotonic": lambda: now}))

    result = local.analyze_local_video(
        video,
        config=PipelineConfig(
            coarse_step_sec=60,
            min_duration_sec=600,
            max_workers=1,
            total_timeout_sec=40.0,
            save_hud_path=str(hud_out),
        ),
        ocr_backend=_FakeClockOCR(clock_by_ts),
    )

    assert len(result.segments) == 1
    assert result.partial is True
    assert "hud_save_timeout" in result.partial_reasons
    assert result.hud_image_path == str(hud_out.resolve())


def test_deadline_hit_during_finalize_preserves_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hitting total deadline after HUD/refinement at finalize still returns detected segments."""
    video = tmp_path / "finalize_deadline.mp4"
    video.write_bytes(b"placeholder")
    now = 0.0

    clock_by_ts = {360: 60, 420: 120, 480: 180}

    def fake_extract(path: Path, ts: int, out: Path, timeout_sec: float = 10.0) -> bool:
        nonlocal now
        if out.name.startswith("bin_"):
            now = 41.0
            return False
        now += 1.0
        _make_frame(out, ts, in_game=True)
        return True

    monkeypatch.setattr(local, "probe_duration", lambda *a, **kw: 900)
    monkeypatch.setattr(local, "extract_frame", fake_extract)
    monkeypatch.setattr(local, "time", type("Clock", (), {"monotonic": lambda: now}))

    result = local.analyze_local_video(
        video,
        config=PipelineConfig(
            coarse_step_sec=60,
            min_duration_sec=600,
            max_workers=1,
            total_timeout_sec=40.0,
            save_hud_path=None,
        ),
        ocr_backend=_FakeClockOCR(clock_by_ts),
    )

    assert len(result.segments) == 1
    assert result.partial is True
    assert "finalize_timeout" in result.partial_reasons


def test_deadline_hit_right_after_coarse_scan_preserves_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the last coarse OCR overruns total deadline after >= 1 segment's observations exist, keep them."""
    video = tmp_path / "post_coarse_deadline.mp4"
    video.write_bytes(b"placeholder")
    now = 0.0

    class OverrunningOCR(_FakeClockOCR):
        def __init__(self, clock_by_ts: dict[int, int | None]) -> None:
            super().__init__(clock_by_ts)
            self.calls = 0

        def read_clock(self, crop: Image.Image) -> tuple[int, str] | None:
            nonlocal now
            self.calls += 1
            res = super().read_clock(crop)
            # After 3 valid observations, overrun total deadline (40s) on the 4th OCR
            if self.calls >= 4:
                now = 41.0
            return res

    clock_by_ts = {0: 60, 60: 120, 840: 900}

    def fake_extract(path: Path, ts: int, out: Path, timeout_sec: float = 10.0) -> bool:
        nonlocal now
        now += 0.5
        _make_frame(out, ts, in_game=True)
        return True

    monkeypatch.setattr(local, "probe_duration", lambda *a, **kw: 900)
    monkeypatch.setattr(local, "extract_frame", fake_extract)
    monkeypatch.setattr(local, "time", type("Clock", (), {"monotonic": lambda: now}))

    result = local.analyze_local_video(
        video,
        config=PipelineConfig(
            coarse_step_sec=60,
            min_duration_sec=600,
            max_workers=1,
            total_timeout_sec=40.0,
        ),
        ocr_backend=OverrunningOCR(clock_by_ts),
    )

    assert len(result.segments) == 1
    assert result.partial is True


def test_cancel_still_raises_even_when_segments_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancellation must still raise ExtractionCancelledError immediately even after segments exist."""
    video = tmp_path / "cancel_after_coarse.mp4"
    video.write_bytes(b"placeholder")
    cancel_event = threading.Event()
    clock_by_ts = {360: 60, 420: 120, 480: 180}

    def fake_extract(
        path: Path,
        ts: int,
        out: Path,
        timeout_sec: float = 10.0,
        *,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        if out.name.startswith("bin_") and cancel_event is not None:
            cancel_event.set()
            return False
        _make_frame(out, ts, in_game=True)
        return True

    monkeypatch.setattr(local, "probe_duration", lambda *a, **kw: 900)
    monkeypatch.setattr(local, "extract_frame", fake_extract)

    with pytest.raises(ExtractionCancelledError):
        local.analyze_local_video(
            video,
            config=PipelineConfig(
                coarse_step_sec=60,
                min_duration_sec=600,
                max_workers=1,
                total_timeout_sec=40.0,
            ),
            ocr_backend=_FakeClockOCR(clock_by_ts),
            cancel_event=cancel_event,
        )


# ---------------------------------------------------------------------------
# B. Zero successful coarse observations + partial must not masquerade as empty
# ---------------------------------------------------------------------------


def test_zero_successful_samples_with_budget_exhausted_raises_timeout_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """0 successful coarse samples + partial (budget exhausted) raises ExtractionTimeoutError with reason code."""
    video = tmp_path / "zero_obs.mp4"
    video.write_bytes(b"placeholder")
    now = 0.0

    def slow_fail(path: Path, ts: int, out: Path, timeout_sec: float = 10.0) -> bool:
        nonlocal now
        # First two probes fail slowly so slots < 1 -> coarse_budget_exhausted with 0 observations
        now += 3.5
        return False

    monkeypatch.setattr(local, "probe_duration", lambda *a, **kw: 900)
    monkeypatch.setattr(local, "extract_frame", slow_fail)
    monkeypatch.setattr(local, "time", type("Clock", (), {"monotonic": lambda: now}))

    with pytest.raises(ExtractionTimeoutError, match="extract_budget_exhausted"):
        local.analyze_local_video(
            video,
            config=PipelineConfig(
                coarse_step_sec=60,
                min_duration_sec=600,
                max_workers=1,
                total_timeout_sec=10.0,
            ),
            ocr_backend=_FakeClockOCR({}),
        )


def test_zero_successful_samples_with_circuit_breaker_raises_timeout_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """0 successful coarse samples + circuit breaker must not return empty segments."""
    video = tmp_path / "zero_obs_cb.mp4"
    video.write_bytes(b"placeholder")

    monkeypatch.setattr(local, "probe_duration", lambda *a, **kw: 3600)
    monkeypatch.setattr(local, "extract_frame", lambda *a, **kw: False)

    with pytest.raises(ExtractionTimeoutError, match="extract_budget_exhausted"):
        local.analyze_local_video(
            video,
            config=PipelineConfig(
                coarse_step_sec=60,
                min_duration_sec=600,
                max_workers=1,
                total_timeout_sec=40.0,
            ),
            ocr_backend=_FakeClockOCR({}),
        )


# ---------------------------------------------------------------------------
# C. SparseFLV fallback diagnostics & AnalysisResult serialization
# ---------------------------------------------------------------------------


def test_sparse_flv_open_with_reason_reports_all_fallback_reasons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mp4 = tmp_path / "clip.mp4"
    mp4.write_bytes(b"\x00" * 64)
    assert flv.SparseFLV.open_with_reason(mp4, 0) == (None, "no_duration")
    assert flv.SparseFLV.open_with_reason(mp4, 600) == (None, "not_flv")

    small_flv = tmp_path / "small.flv"
    small_flv.write_bytes(b"FLV\x01\x01\x00\x00\x00\x09\x00\x00\x00\x00")
    assert flv.SparseFLV.open_with_reason(small_flv, 600) == (None, "below_min_size")

    monkeypatch.setattr(flv, "_MIN_SIZE", 1)

    bad_hdr = tmp_path / "bad_hdr.flv"
    bad_hdr.write_bytes(b"NOTFLV" + b"\x00" * 64)
    assert flv.SparseFLV.open_with_reason(bad_hdr, 600) == (None, "invalid_header")

    no_avc = tmp_path / "no_avc.flv"
    no_avc.write_bytes(b"FLV\x01\x01\x00\x00\x00\x09\x00\x00\x00\x00" + b"\x00" * 64)
    assert flv.SparseFLV.open_with_reason(no_avc, 600) == (None, "no_avc_header")

    # Valid AVC sequence header tag (packet_type=0), but no keyframe NALU tag (packet_type=1)
    avc_payload = b"\x17\x00\x00\x00\x00\x01\x42\x00\x1e"
    avc_tag = (
        b"\x09"
        + len(avc_payload).to_bytes(3, "big")
        + b"\x00\x00\x00\x00\x00\x00\x00"
        + avc_payload
    )
    avc_tag += len(avc_tag).to_bytes(4, "big")
    no_kf = tmp_path / "no_kf.flv"
    no_kf.write_bytes(b"FLV\x01\x01\x00\x00\x00\x09\x00\x00\x00\x00" + avc_tag)
    assert flv.SparseFLV.open_with_reason(no_kf, 600) == (None, "no_first_keyframe")


def test_analysis_result_sparse_flv_diagnostics_and_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"placeholder")

    def fake_extract(path: Path, ts: int, out: Path, timeout_sec: float = 10.0) -> bool:
        _make_frame(out, ts, in_game=False)
        return True

    monkeypatch.setattr(local, "probe_duration", lambda *a, **kw: 900)
    monkeypatch.setattr(local, "extract_frame", fake_extract)

    res = local.analyze_local_video(
        video,
        config=PipelineConfig(coarse_step_sec=300, min_duration_sec=600, max_workers=1),
        ocr_backend=_FakeClockOCR({}),
    )
    assert res.sparse_flv is False
    assert res.sparse_fallback_reason == "not_flv"
    diag = res.diagnostics()
    assert diag["sparse_flv"] is False
    assert diag["sparse_fallback_reason"] == "not_flv"

    # Roundtrip and backward compat when keys are absent in old dict
    restored = AnalysisResult.from_dict(res.to_dict())
    assert restored.sparse_flv is False
    assert restored.sparse_fallback_reason == "not_flv"

    legacy = res.to_dict()
    legacy.pop("sparse_flv")
    legacy.pop("sparse_fallback_reason")
    legacy_restored = AnalysisResult.from_dict(legacy)
    assert legacy_restored.sparse_flv is False
    assert legacy_restored.sparse_fallback_reason is None


# ---------------------------------------------------------------------------
# D. Tier 2: Per-request cancel kills only that request's ffmpeg process group
# ---------------------------------------------------------------------------


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups required")
def test_tier2_per_request_cancel_kills_only_cancelled_ffmpeg_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        pytest.skip("ffmpeg not installed")

    # Generate a tiny real video for request B to extract normally
    normal_video = tmp_path / "normal.mp4"
    gen = subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=64x64:r=5:d=2",
            "-c:v",
            "mpeg4",
            str(normal_video),
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert gen.returncode == 0, gen.stderr

    # Track spawned Popen instances per request
    spawned: list[subprocess.Popen[Any]] = []
    real_popen = subprocess.Popen

    def spy_popen(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
        # Make request A's ffmpeg run for several seconds by replacing input with a slow lavfi source
        if any("slow_req_a.mp4" in str(part) for part in cmd):
            cmd = [
                ffmpeg_bin,
                "-nostdin",
                "-y",
                "-v",
                "error",
                "-re",
                "-f",
                "lavfi",
                "-i",
                "color=c=red:s=64x64:r=2:d=15",
                "-ss",
                "12",
                "-frames:v",
                "1",
                str(tmp_path / "out_a.jpg"),
            ]
        proc = real_popen(cmd, *args, **kwargs)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(ffmpeg.subprocess, "Popen", spy_popen)

    cancel_a = threading.Event()
    cancel_b = threading.Event()
    err_a: list[BaseException] = []
    res_b: list[bool] = []
    err_b: list[BaseException] = []
    t_cancel: list[float] = []
    t_a_done: list[float] = []

    def run_a() -> None:
        try:
            ffmpeg.extract_frame(
                tmp_path / "slow_req_a.mp4",
                0,
                tmp_path / "out_a.jpg",
                timeout_sec=15.0,
                cancel_event=cancel_a,
            )
        except BaseException as exc:
            err_a.append(exc)
        finally:
            t_a_done.append(time.monotonic())

    def run_b() -> None:
        try:
            ok = ffmpeg.extract_frame(
                normal_video,
                1,
                tmp_path / "out_b.jpg",
                timeout_sec=10.0,
                cancel_event=cancel_b,
            )
            res_b.append(ok)
        except BaseException as exc:
            err_b.append(exc)

    thread_a = threading.Thread(target=run_a, daemon=True)
    thread_b = threading.Thread(target=run_b, daemon=True)
    try:
        thread_a.start()

        # Wait until request A's ffmpeg process is registered in _ACTIVE_PROCS
        wait_deadline = time.monotonic() + 3.0
        proc_a: subprocess.Popen[Any] | None = None
        while time.monotonic() < wait_deadline:
            with ffmpeg._ACTIVE_PROCS_LOCK:
                if ffmpeg._ACTIVE_PROCS:
                    proc_a = next(iter(ffmpeg._ACTIVE_PROCS))
                    break
            time.sleep(0.02)
        assert proc_a is not None, "Request A subprocess did not start in time"

        # Start concurrent request B, then cancel request A
        thread_b.start()

        t_cancel.append(time.monotonic())
        cancel_a.set()

        thread_a.join(timeout=3.0)
        thread_b.join(timeout=8.0)

        assert not thread_a.is_alive(), "Request A did not exit promptly after cancel"
        assert not thread_b.is_alive(), "Request B did not complete"

        assert len(err_a) == 1 and isinstance(err_a[0], ExtractionCancelledError)
        assert (t_a_done[0] - t_cancel[0]) < 1.5, "Request A took too long to cancel"

        # Request A's process must be exited and removed from _ACTIVE_PROCS
        assert proc_a.poll() is not None
        with ffmpeg._ACTIVE_PROCS_LOCK:
            assert proc_a not in ffmpeg._ACTIVE_PROCS
            assert len(ffmpeg._ACTIVE_PROCS) == 0

        # Request B must succeed unaffected
        assert err_b == []
        assert res_b == [True]
        assert (tmp_path / "out_b.jpg").is_file()

        # Verify no leftover spawned subprocesses remain alive
        for proc in spawned:
            assert proc.poll() is not None
    finally:
        cancel_a.set()
        cancel_b.set()
        for proc in spawned:
            if proc.poll() is None:
                ffmpeg._kill_process_group(proc)
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    pass


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups required")
def test_tier2_per_request_cancel_probe_duration_kills_only_own_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    real_popen = subprocess.Popen
    spawned: list[subprocess.Popen[Any]] = []

    def slow_probe_popen(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
        proc = real_popen(
            [sys.executable, "-c", "import time; time.sleep(15)"],
            *args,
            **kwargs,
        )
        spawned.append(proc)
        return proc

    monkeypatch.setattr(ffmpeg, "_require_binary", lambda name: name)
    monkeypatch.setattr(ffmpeg.subprocess, "Popen", slow_probe_popen)

    cancel_event = threading.Event()
    errors: list[BaseException] = []
    t_done: list[float] = []

    def run_probe() -> None:
        try:
            ffmpeg.probe_duration(
                tmp_path / "slow.mp4",
                timeout_sec=15.0,
                cancel_event=cancel_event,
            )
        except BaseException as exc:
            errors.append(exc)
        finally:
            t_done.append(time.monotonic())

    thread = threading.Thread(target=run_probe, daemon=True)
    try:
        thread.start()
        wait_deadline = time.monotonic() + 3.0
        proc: subprocess.Popen[Any] | None = None
        while time.monotonic() < wait_deadline:
            with ffmpeg._ACTIVE_PROCS_LOCK:
                if ffmpeg._ACTIVE_PROCS:
                    proc = next(iter(ffmpeg._ACTIVE_PROCS))
                    break
            time.sleep(0.02)
        assert proc is not None

        t_cancel = time.monotonic()
        cancel_event.set()
        thread.join(timeout=3.0)

        assert not thread.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], ExtractionCancelledError)
        assert (t_done[0] - t_cancel) < 1.5
        assert proc.poll() is not None
        with ffmpeg._ACTIVE_PROCS_LOCK:
            assert proc not in ffmpeg._ACTIVE_PROCS
    finally:
        cancel_event.set()
        for p in spawned:
            if p.poll() is None:
                ffmpeg._kill_process_group(p)
                try:
                    p.wait(timeout=2.0)
                except Exception:
                    pass
