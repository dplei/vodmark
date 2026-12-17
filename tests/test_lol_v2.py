"""Stage 1C regression & integration tests for VodMark v2 LOL extraction."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from vodmark import ffmpeg
from vodmark.ffmpeg import DurationProbeError
from vodmark.games.lol import FrameObservation, detect_lol_segments_v2, stack_hud_strips
from vodmark.models import (
    AnalysisResult,
    ExtractionCancelledError,
    ExtractionTimeoutError,
    PipelineConfig,
)
from vodmark.sources import local


class _EncodedClockOCR:
    """Deterministic ClockOCR reading timestamp from top-right marker pixels."""

    def __init__(self, clock_fn: Any) -> None:
        self._clock_fn = clock_fn

    def read_clock(self, crop: Image.Image) -> tuple[int, str] | None:
        r, g, _ = crop.convert("RGB").getpixel((0, 0))
        ts = r * 256 + g
        sec = self._clock_fn(ts)
        if sec is None:
            return None
        return sec, f"{sec // 60:02d}:{sec % 60:02d}"


def _write_synth_frame(out_path: Path, ts: int, *, hud: bool) -> None:
    img = Image.new("RGB", (320, 180), (16, 18, 26))
    r = (ts // 256) % 256
    g = ts % 256
    for x in range(288, 320):
        for y in range(0, 11):
            img.putpixel((x, y), (r, g, 0))
    if hud:
        for x in range(120, 180):
            for y in range(165, 170):
                img.putpixel((x, y), (25, 205, 35))
            for y in range(170, 174):
                img.putpixel((x, y), (25, 95, 215))
    img.save(out_path, format="PNG")


def _patch_synth_video(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    duration: int,
    *,
    hud_fn: Any,
    fail_ts: set[int] | None = None,
    pts_offset_fn: Any | None = None,
    name: str = "vod.mp4",
) -> tuple[Path, list[int]]:
    video = tmp_path / name
    video.write_bytes(b"placeholder")
    sampled: list[int] = []
    fail_set = fail_ts or set()

    def fake_extract(
        path: Path,
        ts: int,
        out: Path,
        timeout_sec: float = 10.0,
        *,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        sampled.append(ts)
        if ts in fail_set:
            return False
        actual = pts_offset_fn(ts) if pts_offset_fn else ts
        _write_synth_frame(out, actual, hud=bool(hud_fn(actual)))
        return True

    monkeypatch.setattr(local, "probe_duration", lambda *a, **kw: duration)
    monkeypatch.setattr(local, "extract_frame", fake_extract)
    return video, sampled


# ---------------------------------------------------------------------------
# 1. Mixed broadcast: fake clock, isolated color, clock-occluded coexistence
# ---------------------------------------------------------------------------


def test_v2_rejects_clock_without_player_hud_while_v1_preserves_legacy_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spectator / video-player advancing clock with no player HUD is rejected in v2, kept in v1."""
    video, _ = _patch_synth_video(
        monkeypatch, tmp_path, 900, hud_fn=lambda ts: False, name="fake_clock.mp4"
    )
    clock_fn = lambda ts: (ts - 180) if 240 <= ts <= 660 else None

    v2_res = local.extract_local_video(
        video,
        config=PipelineConfig(v2=True, coarse_step_sec=60, min_duration_sec=600, max_workers=1),
        ocr_backend=_EncodedClockOCR(clock_fn),
    )
    assert v2_res.segments == []
    assert v2_res.failure_reason is None
    assert "clock_without_player_hud" in v2_res.excluded_reasons

    # Old v1 default (v2=False) keeps legacy behavior unchanged.
    v1_res = local.extract_local_video(
        video,
        config=PipelineConfig(v2=False, coarse_step_sec=60, min_duration_sec=600, max_workers=1),
        ocr_backend=_EncodedClockOCR(clock_fn),
    )
    assert len(v1_res.segments) == 1


def test_v2_rejects_isolated_hud_color_and_single_hud_with_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Single isolated green HUD hit (with or without fake clock) must not form a match."""
    video, _ = _patch_synth_video(
        monkeypatch,
        tmp_path,
        900,
        # Only a single frame at ts=300 has a green bar; another isolated hit at ts=720 without clock.
        hud_fn=lambda ts: ts in (300, 720),
        name="isolated_color.mp4",
    )
    clock_fn = lambda ts: (ts - 180) if 240 <= ts <= 420 else None

    res = local.extract_local_video(
        video,
        config=PipelineConfig(v2=True, coarse_step_sec=60, min_duration_sec=600, max_workers=1),
        ocr_backend=_EncodedClockOCR(clock_fn),
    )
    assert res.segments == []
    assert res.failure_reason is None
    assert "insufficient_player_hud" in res.excluded_reasons
    assert "isolated_hud_color" in res.excluded_reasons


def test_v2_mixed_broadcast_clock_readable_and_clock_occluded_coexist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Clock-readable match + interlude fake clock + clock-occluded match coexist with gaps preserved."""
    # 0-240: lobby
    # 300-1020: Game 1 (clock readable + player HUD)
    # 1080-1500: Interlude watching a clip (clock readable, NO player HUD) -> excluded
    # 1560-1740: Queue/lobby
    # 1800-2700: Game 2 (clock occluded by webcam -> clock=None, player HUD=True) -> kept!
    # 2760-3000: Lobby
    def hud_fn(ts: int) -> bool:
        return (300 <= ts <= 1020) or (1800 <= ts <= 2700)

    def clock_fn(ts: int) -> int | None:
        if 300 <= ts <= 1020:
            return ts - 280  # starts at 280
        if 1080 <= ts <= 1500:
            return ts - 1000  # fake/video clock with no HUD
        return None

    video, _ = _patch_synth_video(
        monkeypatch, tmp_path, 3000, hud_fn=hud_fn, name="mixed_coexist.mp4"
    )
    hud_out = tmp_path / "hud.jpg"
    res = local.extract_local_video(
        video,
        config=PipelineConfig(
            v2=True, coarse_step_sec=60, min_duration_sec=600, max_workers=1
        ),
        hud_out=hud_out,
        ocr_backend=_EncodedClockOCR(clock_fn),
    )

    assert len(res.segments) == 2
    g1, g2 = res.segments
    assert g1.index == 1 and g1.detection_method == "clock_ocr"
    assert g1.start_sec == 280
    assert 1020 <= g1.end_sec <= 1080
    assert g2.index == 2 and g2.detection_method == "hud_heuristic"
    assert g2.start_sec == 1800
    assert 2700 <= g2.end_sec <= 2760
    # Gap between matches preserved (interlude excluded)
    assert g1.end_sec < g2.start_sec
    assert "clock_without_player_hud" in res.excluded_reasons
    # HUD mapping strictly matches both segments
    assert res.hud_strips_count == 2
    assert res.hud_strip_segment_indices == [1, 2]
    assert hud_out.is_file()


# ---------------------------------------------------------------------------
# 2. Clock reset split & same-match refinement (no crossing / no overlap)
# ---------------------------------------------------------------------------


def test_v2_clock_reset_splits_games_and_refinement_never_crosses_into_next_game(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When Game 2 starts inside Game 1's coarse step window, refinement must only accept Game 1's clock."""
    # Game 1: 120..735 (clock = ts - 100)
    # Brief off-game: 736..749
    # Game 2: 750..1400 (clock resets to ts - 745, within coarse_step=120 of Game 1's last coarse ts=720!)
    def hud_fn(ts: int) -> bool:
        return (120 <= ts <= 735) or (750 <= ts <= 1400)

    def clock_fn(ts: int) -> int | None:
        if 120 <= ts <= 735:
            return ts - 100
        if 750 <= ts <= 1400:
            return ts - 745
        return None

    video, _ = _patch_synth_video(
        monkeypatch, tmp_path, 1500, hud_fn=hud_fn, name="reset_split.mp4"
    )
    res = local.extract_local_video(
        video,
        config=PipelineConfig(v2=True, coarse_step_sec=120, min_duration_sec=600, max_workers=1),
        ocr_backend=_EncodedClockOCR(clock_fn),
    )

    assert len(res.segments) == 2
    g1, g2 = res.segments
    assert g1.start_sec == 100
    assert g1.end_sec <= 738
    assert g2.start_sec == 745
    assert g1.end_sec <= g2.start_sec  # strictly no overlap


# ---------------------------------------------------------------------------
# 3. Cross-P boundaries: new game at head, 3-part middle, tail off-game vs active
# ---------------------------------------------------------------------------


def test_v2_head_new_game_is_not_marked_as_continuation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new match starting near t=0 (clock near 00:00) must NOT set continues_from_prev_part."""
    # Game starts at t=0 with clock=00:02 (inferred_start = -2, within tolerance of 0 -> new game!)
    def hud_fn(ts: int) -> bool:
        return 0 <= ts <= 600

    def clock_fn(ts: int) -> int | None:
        return (ts + 2) if 0 <= ts <= 600 else None

    video, _ = _patch_synth_video(
        monkeypatch, tmp_path, 900, hud_fn=hud_fn, name="new_game_at_head.mp4"
    )
    res = local.extract_local_video(
        video,
        config=PipelineConfig(v2=True, coarse_step_sec=60, min_duration_sec=600, max_workers=1),
        ocr_backend=_EncodedClockOCR(clock_fn),
    )
    assert len(res.segments) == 1
    seg = res.segments[0]
    assert seg.continues_from_prev_part is False
    assert seg.continues_to_next_part is False
    assert seg.start_sec == 0


def test_v2_three_part_middle_segment_sets_both_flags_and_clamps_to_0_and_duration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A single match spanning the entire part sets both flags and clamps to [0, duration]."""
    duration = 900
    video, _ = _patch_synth_video(
        monkeypatch, tmp_path, duration, hud_fn=lambda ts: True, name="middle_part.mp4"
    )
    # Already 10 minutes into the match at t=0 -> raw_start = -600
    clock_fn = lambda ts: 600 + ts

    res = local.extract_local_video(
        video,
        config=PipelineConfig(v2=True, coarse_step_sec=120, min_duration_sec=600, max_workers=1),
        ocr_backend=_EncodedClockOCR(clock_fn),
    )
    assert len(res.segments) == 1
    seg = res.segments[0]
    assert seg.continues_from_prev_part is True
    assert seg.continues_to_next_part is True
    assert seg.start_sec == 0
    assert seg.end_sec == duration


def test_v2_tail_near_boundary_with_explicit_off_game_not_marked_continuing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Match ending at 888s of 900s with explicit off-game at tail (898s) must NOT set continues_to_next_part."""
    duration = 900

    def hud_fn(ts: int) -> bool:
        return 120 <= ts <= 888

    def clock_fn(ts: int) -> int | None:
        return (ts - 120) if 120 <= ts <= 888 else None

    video, _ = _patch_synth_video(
        monkeypatch, tmp_path, duration, hud_fn=hud_fn, name="tail_ended.mp4"
    )
    res = local.extract_local_video(
        video,
        config=PipelineConfig(v2=True, coarse_step_sec=120, min_duration_sec=600, max_workers=1),
        ocr_backend=_EncodedClockOCR(clock_fn),
    )
    assert len(res.segments) == 1
    seg = res.segments[0]
    assert seg.continues_to_next_part is False
    assert seg.end_sec < duration


# ---------------------------------------------------------------------------
# 4. Short-tail (< 600s) continuation vs non-continuation & unknown duration
# ---------------------------------------------------------------------------


def test_v2_short_tail_continuation_kept_while_v1_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reliable short clip (<600s) with multi-frame same-match clock + HUD continuation is kept in v2, skipped in v1."""
    duration = 240
    # Match already at 20:00 at t=0, ends at t=110s; lobby at 111..240s.
    hud_fn = lambda ts: 0 <= ts <= 110
    clock_fn = lambda ts: (1200 + ts) if 0 <= ts <= 110 else None

    video, sampled = _patch_synth_video(
        monkeypatch, tmp_path, duration, hud_fn=hud_fn, name="short_tail_cont.mp4"
    )
    hud_out = tmp_path / "short_hud.jpg"

    v2_res = local.extract_local_video(
        video,
        config=PipelineConfig(v2=True, min_duration_sec=600, max_workers=1),
        hud_out=hud_out,
        ocr_backend=_EncodedClockOCR(clock_fn),
    )
    assert v2_res.skipped is False
    assert len(v2_res.segments) == 1
    seg = v2_res.segments[0]
    assert seg.continues_from_prev_part is True
    assert seg.continues_to_next_part is False
    assert seg.start_sec == 0
    assert 105 <= seg.end_sec <= 115
    assert v2_res.hud_strips_count == 1
    assert v2_res.hud_strip_segment_indices == [1]
    assert hud_out.is_file()

    # v1 default still skips < 600s immediately without sampling frames.
    sampled.clear()
    v1_res = local.extract_local_video(
        video,
        config=PipelineConfig(v2=False, min_duration_sec=600, max_workers=1),
        ocr_backend=_EncodedClockOCR(clock_fn),
    )
    assert v1_res.skipped is True
    assert sampled == []


def test_v2_short_clip_non_continuation_is_skipped_with_bounded_sampling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Short clip (<600s) without continuation evidence (e.g. lobby or brand-new short game) is skipped."""
    duration = 240
    # Brand-new short game from t=20 to t=180 (clock starts at 0 at t=20), lobby at head & tail.
    hud_fn = lambda ts: 20 <= ts <= 180
    clock_fn = lambda ts: (ts - 20) if 20 <= ts <= 180 else None

    video, sampled = _patch_synth_video(
        monkeypatch, tmp_path, duration, hud_fn=hud_fn, name="short_non_cont.mp4"
    )
    res = local.extract_local_video(
        video,
        config=PipelineConfig(v2=True, min_duration_sec=600, max_workers=1),
        ocr_backend=_EncodedClockOCR(clock_fn),
    )
    assert res.skipped is True
    assert res.skip_reason == "duration_below_threshold"
    assert res.segments == []
    # Bounded head-adjacent + tail sampling only
    assert 2 <= len(sampled) <= 8


def test_v2_unknown_duration_raises_duration_probe_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unknown duration (<= 0) must still fail with DurationProbeError in v2, never skip."""
    video = tmp_path / "unknown_dur.mp4"
    video.write_bytes(b"placeholder")
    monkeypatch.setattr(local, "probe_duration", lambda *a, **kw: 0)

    with pytest.raises(DurationProbeError, match="duration_probe_failed"):
        local.extract_local_video(
            video,
            config=PipelineConfig(v2=True, min_duration_sec=600, max_workers=1),
            ocr_backend=_EncodedClockOCR(lambda ts: None),
        )


# ---------------------------------------------------------------------------
# 5. Low coverage (insufficient_coverage), 1B zero-sample, budget & cancel
# ---------------------------------------------------------------------------


def test_v2_insufficient_coverage_reported_when_large_hole_and_zero_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even when adaptive=False, a large observation gap with 0 segments reports insufficient_coverage."""
    # 1200s video, step=60, but frames 180..720 fail -> 660s unverified hole!
    fail_ts = set(range(180, 780, 60))
    video, _ = _patch_synth_video(
        monkeypatch,
        tmp_path,
        1200,
        hud_fn=lambda ts: False,
        fail_ts=fail_ts,
        name="low_cov.mp4",
    )
    res = local.extract_local_video(
        video,
        config=PipelineConfig(v2=True, coarse_step_sec=60, min_duration_sec=600, max_workers=1),
        ocr_backend=_EncodedClockOCR(lambda ts: None),
    )
    assert res.segments == []
    assert res.skipped is False
    assert res.failure_reason == "insufficient_coverage"
    assert "insufficient_coverage" in res.partial_reasons


def test_v2_preserves_1b_zero_sample_failure_and_budget_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1B zero-sample failure and cancellation still raise their respective errors in v2."""
    video = tmp_path / "zero_v2.mp4"
    video.write_bytes(b"placeholder")
    monkeypatch.setattr(local, "probe_duration", lambda *a, **kw: 900)
    monkeypatch.setattr(local, "extract_frame", lambda *a, **kw: False)

    with pytest.raises(ExtractionTimeoutError, match="extract_budget_exhausted"):
        local.extract_local_video(
            video,
            config=PipelineConfig(v2=True, coarse_step_sec=60, min_duration_sec=600, max_workers=1),
            ocr_backend=_EncodedClockOCR(lambda ts: None),
        )

    # Cancel during short-clip sampling
    cancel_event = threading.Event()
    monkeypatch.setattr(local, "probe_duration", lambda *a, **kw: 240)

    def cancelling_extract(*a: Any, **kw: Any) -> bool:
        cancel_event.set()
        return False

    monkeypatch.setattr(local, "extract_frame", cancelling_extract)
    with pytest.raises(ExtractionCancelledError):
        local.extract_local_video(
            video,
            config=PipelineConfig(v2=True, min_duration_sec=600, max_workers=1),
            ocr_backend=_EncodedClockOCR(lambda ts: None),
            cancel_event=cancel_event,
        )


# ---------------------------------------------------------------------------
# 6. HUD stacking uniform row heights & 12-strip cap
# ---------------------------------------------------------------------------


def test_stack_hud_strips_unifies_row_heights_for_mixed_aspect_ratios() -> None:
    """v2 uniform_row_height=True normalizes strips with different aspect ratios to equal row height."""
    s1 = Image.new("RGB", (400, 100), (10, 20, 30))
    s2 = Image.new("RGB", (400, 140), (40, 50, 60))
    s3 = Image.new("RGB", (300, 90), (70, 80, 90))
    stacked = stack_hud_strips([s1, s2, s3], max_width=800, uniform_row_height=True)
    assert stacked.width == 400
    assert stacked.height % 3 == 0
    row_h = stacked.height // 3
    assert row_h == 100
    # Verify middle pixel of each row matches its source strip color
    assert stacked.getpixel((200, row_h // 2)) == (10, 20, 30)
    assert stacked.getpixel((200, row_h + row_h // 2)) == (40, 50, 60)
    assert stacked.getpixel((200, 2 * row_h + row_h // 2)) == (70, 80, 90)


def test_stack_hud_strips_default_preserves_legacy_variable_heights_vs_v2_uniform() -> None:
    """Default stack_hud_strips preserves legacy per-strip aspect ratio heights; v2 unifies them."""
    s1 = Image.new("RGB", (400, 100), (10, 20, 30))
    s2 = Image.new("RGB", (400, 140), (40, 50, 60))
    s3 = Image.new("RGB", (300, 90), (70, 80, 90))

    legacy = stack_hud_strips([s1, s2, s3], max_width=800)
    assert legacy.width == 400
    # s1 -> 100, s2 -> 140, s3 -> int(90 * 400 / 300) = 120 => total 360
    assert legacy.height == 360
    assert legacy.getpixel((200, 50)) == (10, 20, 30)
    assert legacy.getpixel((200, 170)) == (40, 50, 60)
    assert legacy.getpixel((200, 300)) == (70, 80, 90)

    v2 = stack_hud_strips([s1, s2, s3], max_width=800, uniform_row_height=True)
    assert v2.width == 400
    assert v2.height == 300
    assert v2.getpixel((200, 50)) == (10, 20, 30)
    assert v2.getpixel((200, 150)) == (40, 50, 60)
    assert v2.getpixel((200, 250)) == (70, 80, 90)


# ---------------------------------------------------------------------------
# 7. Tier 2: Real local ffmpeg temp video v2 short-tail smoke test
# ---------------------------------------------------------------------------


def test_tier2_real_ffmpeg_v2_short_tail_smoke_and_no_leftovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real ffprobe + ffmpeg on a tiny 36s video with real LoL HUD bars for t=0..22s."""
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        pytest.skip("ffmpeg/ffprobe not installed")

    video = tmp_path / "real_short_tail.mp4"
    # 36s, 320x180, 1 fps: dark background + LoL-like green HP bar & blue mana bar for t in [0, 22].
    vf = (
        "drawbox=x=120:y=164:w=60:h=5:color=0x19CD23@1:t=fill:enable='between(t,0,22)',"
        "drawbox=x=120:y=169:w=60:h=4:color=0x195FD7@1:t=fill:enable='between(t,0,22)'"
    )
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
            "color=c=0x10121A:s=320x180:r=1:d=36",
            "-vf",
            vf,
            "-c:v",
            "mpeg4",
            str(video),
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert gen.returncode == 0, gen.stderr

    # Spy on real extract_frame only to know which timestamp was requested so mock OCR
    # can return a deterministic continuation clock while real ffmpeg decodes the frames.
    last_ts: list[int] = [0]
    real_extract = local.extract_frame

    def spy_extract(
        path: Path,
        ts: int,
        out: Path,
        timeout_sec: float = 10.0,
        *,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        last_ts[0] = ts
        if cancel_event is not None:
            return real_extract(path, ts, out, timeout_sec=timeout_sec, cancel_event=cancel_event)
        return real_extract(path, ts, out, timeout_sec=timeout_sec)

    class _MockContinuationOCR:
        def read_clock(self, crop: Image.Image) -> tuple[int, str] | None:
            ts = last_ts[0]
            if ts <= 22:
                sec = 900 + ts
                return sec, f"{sec // 60:02d}:{sec % 60:02d}"
            return None

    monkeypatch.setattr(local, "extract_frame", spy_extract)

    work_tmp = tmp_path / "isolated_tmp"
    work_tmp.mkdir()
    monkeypatch.setenv("TMPDIR", str(work_tmp))
    hud_out = tmp_path / "tier2_hud.jpg"

    res = local.extract_local_video(
        video,
        config=PipelineConfig(
            v2=True,
            min_duration_sec=600,
            max_workers=1,
            total_timeout_sec=30.0,
        ),
        hud_out=hud_out,
        ocr_backend=_MockContinuationOCR(),
    )

    assert res.skipped is False
    assert res.duration_sec == 36
    assert len(res.segments) == 1
    seg = res.segments[0]
    assert seg.continues_from_prev_part is True
    assert seg.continues_to_next_part is False
    assert seg.start_sec == 0
    assert 18 <= seg.end_sec <= 26
    assert res.hud_strips_count == 1
    assert res.hud_strip_segment_indices == [1]
    assert hud_out.is_file() and hud_out.stat().st_size > 0

    # Verify zero leftover temporary files/directories and zero active subprocesses
    assert list(work_tmp.iterdir()) == []
    with ffmpeg._ACTIVE_PROCS_LOCK:
        assert len(ffmpeg._ACTIVE_PROCS) == 0


# ---------------------------------------------------------------------------
# 8. Additional coverage, soft-degrade, synthetic unit, HUD cap & zero-VLM checks
# ---------------------------------------------------------------------------


def test_v2_mild_adaptive_with_adequate_actual_coverage_is_not_insufficient(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Adaptive=True alone must NOT trigger insufficient_coverage when actual gaps are small."""
    now = 0.0
    video = tmp_path / "mild_adaptive.mp4"
    video.write_bytes(b"placeholder")

    def fake_extract(path: Path, ts: int, out: Path, timeout_sec: float = 10.0) -> bool:
        nonlocal now
        now += 1.2
        _write_synth_frame(out, ts, hud=False)
        return True

    monkeypatch.setattr(local, "probe_duration", lambda *a, **kw: 900)
    monkeypatch.setattr(local, "extract_frame", fake_extract)
    monkeypatch.setattr(local, "time", type("Clock", (), {"monotonic": lambda: now}))

    res = local.extract_local_video(
        video,
        config=PipelineConfig(
            v2=True,
            coarse_step_sec=60,
            min_duration_sec=600,
            max_workers=1,
            total_timeout_sec=16.0,
        ),
        ocr_backend=_EncodedClockOCR(lambda ts: None),
    )
    assert res.adaptive is True
    assert res.segments == []
    assert res.failure_reason is None
    assert "insufficient_coverage" not in res.partial_reasons


def test_v2_soft_degrades_when_budget_hit_after_valid_segment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When >= 1 valid segment is confirmed before deadline, v2 preserves it and marks partial."""
    now = 0.0
    video = tmp_path / "soft_degrade_v2.mp4"
    video.write_bytes(b"placeholder")

    def fake_extract(path: Path, ts: int, out: Path, timeout_sec: float = 10.0) -> bool:
        nonlocal now
        if out.name.startswith("bin_"):
            now = 41.0
            return False
        now += 0.5
        _write_synth_frame(out, ts, hud=(120 <= ts <= 480))
        return True

    clock_fn = lambda ts: (ts - 100) if 120 <= ts <= 480 else None
    monkeypatch.setattr(local, "probe_duration", lambda *a, **kw: 900)
    monkeypatch.setattr(local, "extract_frame", fake_extract)
    monkeypatch.setattr(local, "time", type("Clock", (), {"monotonic": lambda: now}))

    res = local.extract_local_video(
        video,
        config=PipelineConfig(
            v2=True,
            coarse_step_sec=60,
            min_duration_sec=600,
            max_workers=1,
            total_timeout_sec=40.0,
        ),
        ocr_backend=_EncodedClockOCR(clock_fn),
    )
    assert len(res.segments) == 1
    assert res.partial is True
    assert res.failure_reason is None


def test_v2_synthetic_only_first_and_last_can_set_cross_part_flags_and_static_clock_rejected() -> None:
    """Synthetic observation check: only first/last carry cross-P flags; static clock is rejected."""
    obs = [
        # Game 1 continuing from prev part
        FrameObservation(ts=0, clock_sec=600, hud_in_game=True),
        FrameObservation(ts=60, clock_sec=660, hud_in_game=True),
        FrameObservation(ts=120, clock_sec=None, hud_in_game=False),
        # Static/paused replay clock with HUD -> must be rejected, not turned into HUD match
        FrameObservation(ts=300, clock_sec=500, hud_in_game=True),
        FrameObservation(ts=360, clock_sec=500, hud_in_game=True),
        FrameObservation(ts=420, clock_sec=500, hud_in_game=True),
        FrameObservation(ts=480, clock_sec=None, hud_in_game=False),
        # Game 2 middle match
        FrameObservation(ts=600, clock_sec=60, hud_in_game=True),
        FrameObservation(ts=660, clock_sec=120, hud_in_game=True),
        FrameObservation(ts=720, clock_sec=None, hud_in_game=False),
        # Game 3 continuing to next part
        FrameObservation(ts=900, clock_sec=60, hud_in_game=True),
        FrameObservation(ts=1195, clock_sec=355, hud_in_game=True),
    ]
    det = detect_lol_segments_v2(obs, video_duration_sec=1200)
    assert "non_advancing_clock" in det.excluded_reasons
    assert len(det.segments) == 3
    g1, g2, g3 = det.segments
    assert (g1.continues_from_prev_part, g1.continues_to_next_part) == (True, False)
    assert (g2.continues_from_prev_part, g2.continues_to_next_part) == (False, False)
    assert (g3.continues_from_prev_part, g3.continues_to_next_part) == (False, True)
    assert g1.start_sec == 0
    assert g3.end_sec == 1200


def test_v2_extract_local_video_enforces_zero_vlm_and_12_strip_hud_cap_and_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """extract_local_video never invokes VLM, caps HUD strips at 12, and roundtrips diagnostics."""
    def forbid_vlm(*a: Any, **kw: Any) -> Any:
        raise AssertionError("VLM must never be called during extract_local_video")

    monkeypatch.setattr(local, "identify_lol_champions", forbid_vlm)

    # 14 short matches spaced every 200s across 3000s (each 100s long)
    def match_idx(ts: int) -> int | None:
        idx = ts // 200
        offset = ts % 200
        if 0 <= idx < 14 and 20 <= offset <= 120:
            return idx
        return None

    hud_fn = lambda ts: match_idx(ts) is not None
    clock_fn = lambda ts: (ts - (match_idx(ts) * 200 + 10)) if match_idx(ts) is not None else None

    video, _ = _patch_synth_video(
        monkeypatch, tmp_path, 3000, hud_fn=hud_fn, name="many_matches.mp4"
    )
    hud_out = tmp_path / "capped_hud.jpg"
    res = local.extract_local_video(
        video,
        config=PipelineConfig(
            v2=True,
            coarse_step_sec=30,
            min_duration_sec=600,
            max_workers=1,
            enable_vlm=True,  # must be ignored by extract_local_video
        ),
        hud_out=hud_out,
        ocr_backend=_EncodedClockOCR(clock_fn),
    )
    assert len(res.segments) == 14
    assert res.hud_strips_count == 12
    assert res.hud_strip_segment_indices == list(range(1, 13))
    assert res.vlm_tokens is None
    assert hud_out.is_file()

    # AnalysisResult roundtrip and backward compat for old dicts without new fields
    restored = AnalysisResult.from_dict(res.to_dict())
    assert restored == res
    legacy = res.to_dict()
    legacy.pop("excluded_reasons")
    legacy.pop("failure_reason")
    legacy_restored = AnalysisResult.from_dict(legacy)
    assert legacy_restored.excluded_reasons == []
    assert legacy_restored.failure_reason is None


# ---------------------------------------------------------------------------
# 9. Review rework regressions: F1, F2, F3
# ---------------------------------------------------------------------------


def test_v2_f1_clock_occluded_tail_merges_into_same_match_and_refines_to_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F1: Same match with clock occluded in its second half yields 1 match, 1 HUD, refined to exit."""
    # Exact 300-1800 match, clock readable only <= 1080, 60s coarse step.
    hud_fn = lambda ts: 300 <= ts <= 1800
    clock_fn = lambda ts: (ts - 300) if 300 <= ts <= 1080 else None

    video, _ = _patch_synth_video(
        monkeypatch, tmp_path, 2100, hud_fn=hud_fn, name="f1_occluded_tail.mp4"
    )
    hud_out = tmp_path / "f1_hud.jpg"
    res = local.extract_local_video(
        video,
        config=PipelineConfig(v2=True, coarse_step_sec=60, min_duration_sec=600, max_workers=1),
        hud_out=hud_out,
        ocr_backend=_EncodedClockOCR(clock_fn),
    )
    assert len(res.segments) == 1
    seg = res.segments[0]
    assert seg.detection_method == "clock_ocr"
    assert seg.start_sec == 300
    assert 1795 <= seg.end_sec <= 1805
    assert res.hud_strips_count == 1
    assert res.hud_strip_segment_indices == [1]
    assert hud_out.is_file()

    # Exit between coarse samples (at 1835): refinement must advance through clock-missing HUD frames.
    hud_fn_mid = lambda ts: 300 <= ts <= 1835
    video2, _ = _patch_synth_video(
        monkeypatch, tmp_path, 2100, hud_fn=hud_fn_mid, name="f1_occluded_tail_refine.mp4"
    )
    res2 = local.extract_local_video(
        video2,
        config=PipelineConfig(v2=True, coarse_step_sec=60, min_duration_sec=600, max_workers=1),
        ocr_backend=_EncodedClockOCR(clock_fn),
    )
    assert len(res2.segments) == 1
    assert res2.segments[0].start_sec == 300
    assert 1832 <= res2.segments[0].end_sec <= 1838


def test_v2_f1_clock_occluded_tail_does_not_swallow_separate_hud_match_after_off_game_or_hole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F1 control: explicit off-game or large hole separates next independent pure-HUD match."""
    # Game 1: 300..1200 (clock <= 660, HUD continues to 1200)
    # Off-game: 1201..1439
    # Game 2: 1440..1860 (pure HUD, no clock)
    hud_fn = lambda ts: (300 <= ts <= 1200) or (1440 <= ts <= 1860)
    clock_fn = lambda ts: (ts - 300) if 300 <= ts <= 660 else None

    video, _ = _patch_synth_video(
        monkeypatch, tmp_path, 2100, hud_fn=hud_fn, name="f1_control_separate_hud.mp4"
    )
    hud_out = tmp_path / "f1_control_hud.jpg"
    res = local.extract_local_video(
        video,
        config=PipelineConfig(v2=True, coarse_step_sec=60, min_duration_sec=600, max_workers=1),
        hud_out=hud_out,
        ocr_backend=_EncodedClockOCR(clock_fn),
    )
    assert len(res.segments) == 2
    g1, g2 = res.segments
    assert g1.detection_method == "clock_ocr"
    assert g1.start_sec == 300
    assert 1195 <= g1.end_sec <= 1205
    assert g2.detection_method == "hud_heuristic"
    assert g2.start_sec == 1440
    assert 1855 <= g2.end_sec <= 1865
    assert res.hud_strips_count == 2
    assert res.hud_strip_segment_indices == [1, 2]

    # Large unverified hole between clock match and later pure-HUD match must also keep them separate.
    obs_hole = [
        FrameObservation(ts=300, clock_sec=0, hud_in_game=True),
        FrameObservation(ts=360, clock_sec=60, hud_in_game=True),
        FrameObservation(ts=900, clock_sec=None, hud_in_game=True),
        FrameObservation(ts=1020, clock_sec=None, hud_in_game=True),
        FrameObservation(ts=1140, clock_sec=None, hud_in_game=True),
    ]
    det = detect_lol_segments_v2(obs_hole, video_duration_sec=1500, max_hud_gap_sec=120)
    assert len(det.segments) == 2
    assert det.segments[0].end_sec == 360
    assert det.segments[1].start_sec == 900


def test_v2_f2_no_inferred_start_overwrite_off_game_and_no_merge_across_off_game() -> None:
    """F2: Inferred start never overwrites known off-game; clock clustering never merges across off-game."""
    # Case 2a: known off-game at 0, 120 before clock at 240, 360 with raw_start = -960.
    obs_wait = [
        FrameObservation(ts=0, clock_sec=None, hud_in_game=False),
        FrameObservation(ts=120, clock_sec=None, hud_in_game=False),
        FrameObservation(ts=240, clock_sec=1200, hud_in_game=True),
        FrameObservation(ts=360, clock_sec=1320, hud_in_game=True),
    ]
    det_wait = detect_lol_segments_v2(obs_wait, video_duration_sec=600)
    assert len(det_wait.segments) == 1
    seg = det_wait.segments[0]
    assert seg.start_sec == 240
    assert seg.end_sec == 360
    assert seg.continues_from_prev_part is False

    # Case 2b: explicit off-game at 240 splits same-slope clock observations.
    obs_split = [
        FrameObservation(ts=0, clock_sec=200, hud_in_game=True),
        FrameObservation(ts=120, clock_sec=320, hud_in_game=True),
        FrameObservation(ts=240, clock_sec=None, hud_in_game=False),
        FrameObservation(ts=360, clock_sec=560, hud_in_game=True),
        FrameObservation(ts=480, clock_sec=680, hud_in_game=True),
    ]
    det_split = detect_lol_segments_v2(obs_split, video_duration_sec=600)
    assert len(det_split.segments) == 2
    g1, g2 = det_split.segments
    assert (g1.start_sec, g1.end_sec, g1.continues_from_prev_part) == (0, 120, True)
    assert (g2.start_sec, g2.end_sec, g2.continues_from_prev_part) == (360, 480, False)


def test_v2_f3_hud_fallback_no_cross_conflicting_clocks_and_strict_cross_part_evidence() -> None:
    """F3: HUD fallback never crosses conflicting clocks; pure HUD never infers prev continuation; true head/tail & sorting."""
    # Conflicting clocks [(0, 300, True), (120, 20, True)] must NOT merge via HUD fallback.
    det_reset = detect_lol_segments_v2(
        [
            FrameObservation(ts=0, clock_sec=300, hud_in_game=True),
            FrameObservation(ts=120, clock_sec=20, hud_in_game=True),
        ],
        video_duration_sec=600,
    )
    assert det_reset.segments == []

    # Pure HUD starting at ts=0 must NOT infer continues_from_prev_part merely from position near 0.
    det_hud_zero = detect_lol_segments_v2(
        [
            FrameObservation(ts=0, clock_sec=None, hud_in_game=True),
            FrameObservation(ts=60, clock_sec=None, hud_in_game=True),
            FrameObservation(ts=120, clock_sec=None, hud_in_game=True),
            FrameObservation(ts=180, clock_sec=None, hud_in_game=True),
            FrameObservation(ts=240, clock_sec=None, hud_in_game=False),
        ],
        video_duration_sec=600,
    )
    assert len(det_hud_zero.segments) == 1
    assert det_hud_zero.segments[0].start_sec == 0
    assert det_hud_zero.segments[0].continues_from_prev_part is False

    # Missing head samples + negative inferred start in second half must NOT claim head continuation.
    det_missing_head = detect_lol_segments_v2(
        [
            FrameObservation(ts=240, clock_sec=1200, hud_in_game=True),
            FrameObservation(ts=360, clock_sec=1320, hud_in_game=True),
        ],
        video_duration_sec=600,
    )
    assert len(det_missing_head.segments) == 1
    assert det_missing_head.segments[0].continues_from_prev_part is False
    assert det_missing_head.segments[0].start_sec == 240

    # Mixed HUD-first + clock-last must sort chronologically before checking head/tail cross-part flags.
    det_mixed_1 = detect_lol_segments_v2(
        [
            FrameObservation(ts=0, clock_sec=None, hud_in_game=True),
            FrameObservation(ts=60, clock_sec=None, hud_in_game=True),
            FrameObservation(ts=180, clock_sec=None, hud_in_game=True),
            FrameObservation(ts=240, clock_sec=None, hud_in_game=False),
            FrameObservation(ts=360, clock_sec=60, hud_in_game=True),
            FrameObservation(ts=595, clock_sec=295, hud_in_game=True),
        ],
        video_duration_sec=600,
    )
    assert len(det_mixed_1.segments) == 2
    m1, m2 = det_mixed_1.segments
    assert (m1.detection_method, m1.continues_from_prev_part, m1.continues_to_next_part) == (
        "hud_heuristic",
        False,
        False,
    )
    assert (m2.detection_method, m2.continues_from_prev_part, m2.continues_to_next_part) == (
        "clock_ocr",
        False,
        True,
    )
    assert m2.end_sec == 600

    # Mixed clock-first + HUD-last: only first can continue from prev, only last can continue to next.
    det_mixed_2 = detect_lol_segments_v2(
        [
            FrameObservation(ts=0, clock_sec=600, hud_in_game=True),
            FrameObservation(ts=120, clock_sec=720, hud_in_game=True),
            FrameObservation(ts=240, clock_sec=None, hud_in_game=False),
            FrameObservation(ts=360, clock_sec=None, hud_in_game=True),
            FrameObservation(ts=480, clock_sec=None, hud_in_game=True),
            FrameObservation(ts=595, clock_sec=None, hud_in_game=True),
        ],
        video_duration_sec=600,
    )
    assert len(det_mixed_2.segments) == 2
    n1, n2 = det_mixed_2.segments
    assert (n1.detection_method, n1.continues_from_prev_part, n1.continues_to_next_part) == (
        "clock_ocr",
        True,
        False,
    )
    assert (n2.detection_method, n2.continues_from_prev_part, n2.continues_to_next_part) == (
        "hud_heuristic",
        False,
        True,
    )
    assert n1.start_sec == 0
    assert n2.end_sec == 600


@pytest.mark.parametrize("first_clock", [60, 120, 360])
def test_v2_continuation_with_clock_occluded_at_head(first_clock: int) -> None:
    observations = [
        FrameObservation(t, None if t < first_clock else 1200 + t, True)
        for t in range(0, first_clock + 121, 60)
    ]
    observations.append(FrameObservation(first_clock + 180, None, False))
    result = detect_lol_segments_v2(observations, video_duration_sec=900, max_hud_gap_sec=120)
    (seg,) = result.segments
    assert (seg.start_sec, seg.end_sec, seg.continues_from_prev_part) == (0, first_clock + 120, True)
    assert result.meta[0].hud_count == len(observations) - 1


@pytest.mark.parametrize("barrier", [[], [FrameObservation(120, None, False)], [FrameObservation(120, 15, True)]])
def test_v2_head_hud_cannot_bridge_gap_exit_or_other_clock(barrier: list[FrameObservation]) -> None:
    observations = [
        FrameObservation(0, None, True),
        *barrier,
        FrameObservation(240, 1440, True),
        FrameObservation(360, 1560, True),
    ]
    result = detect_lol_segments_v2(observations, video_duration_sec=600, max_hud_gap_sec=120)
    clock = result.segments[-1]
    assert clock.start_sec == 240
    assert not clock.continues_from_prev_part
