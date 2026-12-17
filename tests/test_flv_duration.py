"""Tests for bounded FLV duration scanning, probe_duration recovery, and short-clip guard."""

from __future__ import annotations

import json
import logging
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from vodmark import ffmpeg
from vodmark.models import PipelineConfig
from vodmark.sources import flv, local


# ---------------------------------------------------------------------------
# Synthetic FLV builder helpers (pure Python, fast, no external tools)
# ---------------------------------------------------------------------------

FLV_HEADER = b"FLV\x01\x05\x00\x00\x00\x09\x00\x00\x00\x00"


def _make_tag(tag_type: int, ts_ms: int, payload: bytes, stream_id: int = 0) -> bytes:
    """Build a single FLV tag + trailing 4-byte PreviousTagSize."""
    data_size = len(payload)
    ts_low = ts_ms & 0xFFFFFF
    ts_ext = (ts_ms >> 24) & 0xFF
    header = (
        bytes([tag_type])
        + data_size.to_bytes(3, "big")
        + ts_low.to_bytes(3, "big")
        + bytes([ts_ext])
        + stream_id.to_bytes(3, "big")
    )
    tag = header + payload
    return tag + len(tag).to_bytes(4, "big")


def _avc_seq_header(ts_ms: int = 0) -> bytes:
    # FrameType=1 (keyframe), CodecID=7 (AVC), AVCPacketType=0 (seq header), CTS=0
    return _make_tag(9, ts_ms, b"\x17\x00\x00\x00\x00\x01\x42\x00\x1e")


def _avc_eos_tag(ts_ms: int) -> bytes:
    # FrameType=1, CodecID=7 (AVC), AVCPacketType=2 (end of sequence), CTS=0
    return _make_tag(9, ts_ms, b"\x17\x02\x00\x00\x00")


def _avc_frame(ts_ms: int, payload_extra: bytes = b"\x00\x00\x00\x01\x65\x88") -> bytes:
    # FrameType=1 (keyframe) or 2 (inter), CodecID=7 (AVC), AVCPacketType=1 (NALU), CTS=0
    return _make_tag(9, ts_ms, b"\x17\x01\x00\x00\x00" + payload_extra)


def _aac_seq_header(ts_ms: int = 0) -> bytes:
    # SoundFormat=10 (AAC), AACPacketType=0 (seq header)
    return _make_tag(8, ts_ms, b"\xaf\x00\x12\x10")


def _aac_frame(ts_ms: int, payload_extra: bytes = b"\x21\x10\x04\x60") -> bytes:
    # SoundFormat=10 (AAC), AACPacketType=1 (raw)
    return _make_tag(8, ts_ms, b"\xaf\x01" + payload_extra)


def _script_tag(ts_ms: int = 0, body: bytes = b"\x02\x00\x0aonMetaData\x08\x00\x00\x00\x00\x00\x00\x09") -> bytes:
    return _make_tag(18, ts_ms, body)


def _build_synthetic_flv(
    timestamps_ms: list[int],
    *,
    offset_ms: int = 0,
    include_script_head: bool = True,
    include_seq_header: bool = True,
    trailing_tags: list[bytes] | None = None,
    payload_extra: bytes = b"\x00\x00\x00\x01\x65\x88",
) -> bytes:
    parts: list[bytes] = [FLV_HEADER]
    if include_script_head:
        parts.append(_script_tag(0))
    if include_seq_header:
        parts.append(_avc_seq_header(offset_ms))
    for ts in timestamps_ms:
        parts.append(_avc_frame(offset_ms + ts, payload_extra=payload_extra))
    if trailing_tags:
        parts.extend(trailing_tags)
    return b"".join(parts)


def _mutate_flv(data: bytes, mutation: str) -> bytes:
    if mutation == "intact":
        return data
    if mutation == "drop_last_byte":
        return data[:-1]
    if mutation == "append_0x01":
        return data + b"\x01"
    if mutation == "zero_last_prev_tag_size":
        return data[:-4] + b"\x00\x00\x00\x00"
    raise ValueError(f"Unknown mutation: {mutation}")


def _mock_ffprobe(monkeypatch, stdout: str, returncode: int = 0, stderr: str = ""):
    class FakePopen:
        def __init__(self, cmd, **kwargs):
            self.cmd = cmd
            self.returncode = returncode
            self.pid = 0

        def communicate(self, timeout=None):
            return stdout, stderr

        def kill(self):
            pass

    monkeypatch.setattr(ffmpeg, "_require_binary", lambda name: name)
    monkeypatch.setattr(ffmpeg.subprocess, "Popen", FakePopen)


# ---------------------------------------------------------------------------
# 1. Pure Python synthetic FLV bounded scan tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("offset_ms", [0, 7_365_449])
@pytest.mark.parametrize(
    "mutation",
    ["intact", "drop_last_byte", "append_0x01", "zero_last_prev_tag_size"],
)
def test_scan_duration_recovers_all_variants(tmp_path: Path, offset_ms: int, mutation: str):
    # 1 fps tags at start and end reaching 3,600,350 ms
    timestamps = [0, 1000, 2000, 3_598_000, 3_599_000, 3_600_000, 3_600_350]
    raw = _build_synthetic_flv(timestamps, offset_ms=offset_ms)
    video = tmp_path / f"sample_{offset_ms}_{mutation}.flv"
    video.write_bytes(_mutate_flv(raw, mutation))

    dur = flv.scan_duration(video)
    assert dur is not None
    assert abs(dur - 3600.35) <= 0.01


def test_scan_duration_truncated_final_payload_falls_back_to_prev_tag(tmp_path: Path):
    timestamps = [0, 1000, 2000, 3_598_000, 3_599_000, 3_600_350]
    raw = _build_synthetic_flv(timestamps, payload_extra=b"\xaa" * 64)
    # Truncate 30 bytes from the end so the final tag's payload is incomplete
    video = tmp_path / "truncated_payload.flv"
    video.write_bytes(raw[:-30])

    dur = flv.scan_duration(video)
    assert dur is not None
    assert abs(dur - 3599.0) <= 0.01


def test_scan_duration_ignores_trailing_script_and_eos_tags(tmp_path: Path):
    timestamps = [0, 1000, 2000, 3_599_000, 3_600_350]
    trailing = [
        _avc_eos_tag(3_600_350),
        _script_tag(0),
        _script_tag(99_999_999),
    ]
    raw = _build_synthetic_flv(timestamps, trailing_tags=trailing)
    video = tmp_path / "trailing_script.flv"
    video.write_bytes(raw)

    dur = flv.scan_duration(video)
    assert dur is not None
    assert abs(dur - 3600.35) <= 0.01


def test_scan_duration_ignores_fake_signature_inside_payload(tmp_path: Path):
    # Embed a complete fake video tag (with bogus timestamp 9_999_999 ms and valid
    # PreviousTagSize) inside a real video tag's payload, then zero the final
    # PreviousTagSize to force fallback tail scanning.
    fake_tag = _avc_frame(9_999_999, payload_extra=b"\x11\x22\x33\x44")
    timestamps = [0, 1000, 2000, 3_598_000, 3_599_000, 3_600_350]
    raw = _build_synthetic_flv(timestamps, payload_extra=b"\x55" * 16 + fake_tag + b"\x66" * 16)
    video = tmp_path / "fake_sig.flv"
    video.write_bytes(_mutate_flv(raw, "zero_last_prev_tag_size"))

    dur = flv.scan_duration(video)
    assert dur is not None
    assert abs(dur - 3600.35) <= 0.01


def test_scan_duration_stitches_extended_timestamp_high_byte(tmp_path: Path):
    # Start above 2^24 ms (~4.66 hours = 16,777,216 ms) so TimestampExtended > 0
    offset_ms = 20_000_000
    timestamps = [0, 1000, 2000, 3_599_000, 3_600_350]
    raw = _build_synthetic_flv(timestamps, offset_ms=offset_ms)
    video = tmp_path / "ext_ts.flv"
    video.write_bytes(raw)

    dur = flv.scan_duration(video)
    assert dur is not None
    assert abs(dur - 3600.35) <= 0.01


def test_scan_duration_audio_only_flv(tmp_path: Path):
    parts = [
        FLV_HEADER,
        _script_tag(0),
        _aac_seq_header(0),
        _aac_frame(0),
        _aac_frame(1000),
        _aac_frame(300_000),
        _aac_frame(300_500),
    ]
    video = tmp_path / "audio_only.flv"
    video.write_bytes(b"".join(parts))

    dur = flv.scan_duration(video)
    assert dur is not None
    assert abs(dur - 300.5) <= 0.01


def test_scan_duration_rejects_corrupt_unrecoverable(tmp_path: Path):
    # Valid header + head tags, followed by unrecoverable garbage at tail
    head = FLV_HEADER + _avc_seq_header(0) + _avc_frame(0)
    video = tmp_path / "corrupt.flv"
    video.write_bytes(head + b"\xff" * 4096)
    assert flv.scan_duration(video) is None

    # Completely invalid header
    bad = tmp_path / "not_flv.flv"
    bad.write_bytes(b"NOTFLV" + b"\x00" * 1024)
    assert flv.scan_duration(bad) is None


def test_scan_duration_rejects_wraparound_and_clock_reset(tmp_path: Path):
    # 32-bit wraparound: starts near 2^32 - 1000, ends at 5000
    wrap = tmp_path / "wrap.flv"
    wrap.write_bytes(
        FLV_HEADER
        + _avc_seq_header(0xFFFF_FC00)
        + _avc_frame(0xFFFF_FC00)
        + _avc_frame(0xFFFF_FE00)
        + _avc_frame(1000)
        + _avc_frame(5000)
    )
    assert flv.scan_duration(wrap) is None

    # Clock reset in tail: 0 -> 1000 -> 3600000 -> 10000 -> 11000
    reset = tmp_path / "reset.flv"
    reset.write_bytes(
        _build_synthetic_flv([0, 1000, 3_600_000, 10_000, 11_000])
    )
    assert flv.scan_duration(reset) is None


def test_scan_duration_non_flv_returns_none(tmp_path: Path):
    mp4 = tmp_path / "clip.mp4"
    mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 512)
    assert flv.scan_duration(mp4) is None


def test_scan_duration_bounded_read_at_most_16_mib(tmp_path: Path, monkeypatch):
    # Create a > 20 MiB FLV with valid head tags, 20 MiB of zero padding in the
    # middle (outside both 8 MiB windows), and a valid tail chain.
    head = FLV_HEADER + _script_tag(0) + _avc_seq_header(0) + _avc_frame(0) + _avc_frame(1000)
    tail = (
        _avc_frame(3_598_000)
        + _avc_frame(3_599_000)
        + _avc_frame(3_600_000)
        + _avc_frame(3_600_350)
    )
    video = tmp_path / "large.flv"
    with video.open("wb") as f:
        f.write(head)
        f.seek(20 * 1024 * 1024)
        f.write(tail)

    bytes_read = 0
    real_open = Path.open

    class CountingStream:
        def __init__(self, inner):
            self._inner = inner

        def read(self, n=-1):
            nonlocal bytes_read
            chunk = self._inner.read(n)
            bytes_read += len(chunk)
            return chunk

        def seek(self, offset, whence=0):
            return self._inner.seek(offset, whence)

        def tell(self):
            return self._inner.tell()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

    def counting_open(self, mode="r", *args, **kwargs):
        stream = real_open(self, mode, *args, **kwargs)
        if self == video and "b" in mode:
            return CountingStream(stream)
        return stream

    monkeypatch.setattr(Path, "open", counting_open)
    dur = flv.scan_duration(video)
    assert dur is not None
    assert abs(dur - 3600.35) <= 0.01
    assert bytes_read <= 16 * 1024 * 1024


# ---------------------------------------------------------------------------
# 2. probe_duration cross-check, recovery & DurationProbeError tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stdout,returncode",
    [
        (json.dumps({"format": {"duration": "0.000000", "start_time": "0.000000"}}), 0),
        (json.dumps({"format": {"duration": "N/A", "start_time": "N/A"}}), 0),
        (json.dumps({"format": {"duration": "-5.0", "start_time": "0.0"}}), 0),
        (json.dumps({"format": {"duration": "NaN", "start_time": "0.0"}}), 0),
        (json.dumps({"format": {"duration": "inf", "start_time": "0.0"}}), 0),
        ("", 1),
    ],
)
def test_probe_duration_recovers_flv_and_logs_warning(
    tmp_path: Path, monkeypatch, caplog, stdout: str, returncode: int
):
    video = tmp_path / "broken_meta.flv"
    video.write_bytes(
        _mutate_flv(
            _build_synthetic_flv([0, 1000, 3_599_000, 3_600_350], offset_ms=7_365_449),
            "zero_last_prev_tag_size",
        )
    )
    _mock_ffprobe(monkeypatch, stdout, returncode=returncode, stderr="invalid data")

    with caplog.at_level(logging.WARNING):
        dur = ffmpeg.probe_duration(video)

    assert dur == 3600
    assert any("duration_recovered_from=flv_bounded_scan" in rec.getMessage() for rec in caplog.records)


@pytest.mark.parametrize("reported", ["10965.799", "3600.350"])
def test_probe_duration_handles_absolute_and_relative_flv_clock(
    tmp_path: Path, monkeypatch, reported: str
):
    video = tmp_path / "abs_clock.flv"
    video.write_bytes(
        _build_synthetic_flv([0, 1000, 3_599_000, 3_600_350], offset_ms=7_365_449)
    )
    _mock_ffprobe(
        monkeypatch,
        json.dumps({"format": {"duration": reported, "start_time": "7365.449"}}),
    )
    assert ffmpeg.probe_duration(video) == 3600


def test_probe_duration_normal_flv_passes_through(tmp_path: Path, monkeypatch):
    video = tmp_path / "short.flv"
    video.write_bytes(_build_synthetic_flv([0, 1000, 299_000, 300_200]))
    _mock_ffprobe(
        monkeypatch,
        json.dumps({"format": {"duration": "300.200", "start_time": "0.000"}}),
    )
    assert ffmpeg.probe_duration(video) == 300


def test_probe_duration_raises_on_unexplainable_conflict(tmp_path: Path, monkeypatch):
    video = tmp_path / "conflict.flv"
    video.write_bytes(_build_synthetic_flv([0, 1000, 3_599_000, 3_600_350]))
    # ffprobe claims 120s while FLV bounded scan proves 3600.35s
    _mock_ffprobe(
        monkeypatch,
        json.dumps({"format": {"duration": "120.0", "start_time": "0.0"}}),
    )
    with pytest.raises(ffmpeg.DurationProbeError, match="duration_probe_failed"):
        ffmpeg.probe_duration(video)


def test_probe_duration_raises_on_unrecoverable_flv(tmp_path: Path, monkeypatch):
    video = tmp_path / "unrecoverable.flv"
    video.write_bytes(b"FLV\x01\x01\x00\x00\x00\x09\x00\x00\x00\x00" + b"\xff" * 512)
    _mock_ffprobe(
        monkeypatch,
        json.dumps({"format": {"duration": "0.0", "start_time": "0.0"}}),
    )
    with pytest.raises(ffmpeg.DurationProbeError, match="duration_probe_failed"):
        ffmpeg.probe_duration(video)


@pytest.mark.parametrize(
    "stdout,returncode",
    [
        (json.dumps({"format": {"duration": "0.0"}}), 0),
        (json.dumps({"format": {"duration": "-10.0"}}), 0),
        (json.dumps({"format": {"duration": "NaN"}}), 0),
        (json.dumps({"format": {"duration": "inf"}}), 0),
        (json.dumps({"format": {"duration": "N/A"}}), 0),
        ("", 1),
    ],
)
def test_probe_duration_non_flv_rejects_invalid_duration(
    tmp_path: Path, monkeypatch, stdout: str, returncode: int
):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"\x00" * 64)
    _mock_ffprobe(monkeypatch, stdout, returncode=returncode)
    with pytest.raises(ffmpeg.DurationProbeError, match="duration_probe_failed"):
        ffmpeg.probe_duration(video)


def test_probe_duration_non_flv_normal_value(tmp_path: Path, monkeypatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"\x00" * 64)
    _mock_ffprobe(monkeypatch, json.dumps({"format": {"duration": "300.9"}}))
    assert ffmpeg.probe_duration(video) == 300


# ---------------------------------------------------------------------------
# 3. extract_local_video layer: unknown duration fails, never skipped
# ---------------------------------------------------------------------------


def test_extract_local_video_unknown_duration_raises_not_skipped(tmp_path: Path, monkeypatch):
    video = tmp_path / "corrupt.flv"
    video.write_bytes(b"FLV\x01\x01\x00\x00\x00\x09\x00\x00\x00\x00" + b"\xff" * 256)
    _mock_ffprobe(
        monkeypatch,
        json.dumps({"format": {"duration": "0.0", "start_time": "0.0"}}),
    )

    with pytest.raises(ffmpeg.DurationProbeError, match="duration_probe_failed"):
        local.extract_local_video(video, config=PipelineConfig(min_duration_sec=600))


def test_extract_local_video_zero_from_mocked_probe_raises_not_skipped(tmp_path: Path, monkeypatch):
    video = tmp_path / "zero.flv"
    video.write_bytes(b"\x00" * 32)
    monkeypatch.setattr(local, "probe_duration", lambda *a, **kw: 0)

    with pytest.raises(ffmpeg.DurationProbeError, match="duration_probe_failed"):
        local.extract_local_video(video, config=PipelineConfig(min_duration_sec=600))


def test_extract_local_video_normal_short_clip_still_skipped(tmp_path: Path, monkeypatch):
    video = tmp_path / "short.flv"
    video.write_bytes(_build_synthetic_flv([0, 1000, 299_000, 300_000]))
    _mock_ffprobe(
        monkeypatch,
        json.dumps({"format": {"duration": "300.0", "start_time": "0.0"}}),
    )

    result = local.extract_local_video(video, config=PipelineConfig(min_duration_sec=600))
    assert result.skipped is True
    assert result.duration_sec == 300
    assert result.skip_reason is not None
    assert "duration_below_threshold" in result.skip_reason


def test_extract_local_video_recovered_3600s_not_skipped(tmp_path: Path, monkeypatch):
    video = tmp_path / "recovered.flv"
    video.write_bytes(
        _mutate_flv(
            _build_synthetic_flv([0, 1000, 3_599_000, 3_600_350], offset_ms=7_365_449),
            "drop_last_byte",
        )
    )
    _mock_ffprobe(
        monkeypatch,
        json.dumps({"format": {"duration": "0.0", "start_time": "0.0"}}),
    )

    class DummyOCR:
        def read_clock(self, crop):
            return None

    # Stub coarse scan so we don't invoke real ffmpeg/OCR after duration recovery
    monkeypatch.setattr(local, "_coarse_scan", lambda *a, **kw: ([], {}))

    result = local.extract_local_video(
        video,
        config=PipelineConfig(min_duration_sec=600),
        ocr_backend=DummyOCR(),
    )
    assert result.skipped is False
    assert result.duration_sec == 3600
    assert result.skip_reason is None


@pytest.mark.parametrize("reported_start", ["0.000000", "0.020000"])
def test_probe_duration_late_video_start_relative_clock_not_shortened(
    tmp_path: Path, monkeypatch, reported_start: str
):
    """R1: Intact relative-clock FLV where video starts ~8s after audio must keep 605s."""
    parts = [
        FLV_HEADER,
        _script_tag(0),
        _aac_seq_header(0),
        _aac_frame(0),
        _aac_frame(1000),
        _avc_seq_header(8_023),
        _avc_frame(8_023),
        _avc_frame(9_023),
        _aac_frame(604_000),
        _avc_frame(604_000),
        _avc_frame(604_990),
        _aac_frame(605_023),
    ]
    video = tmp_path / f"late_video_{reported_start}.flv"
    video.write_bytes(b"".join(parts))

    _mock_ffprobe(
        monkeypatch,
        json.dumps({"format": {"duration": "605.023", "start_time": reported_start}}),
    )

    assert ffmpeg.probe_duration(video) == 605

    class DummyOCR:
        def read_clock(self, crop):
            return None

    monkeypatch.setattr(local, "_coarse_scan", lambda *a, **kw: ([], {}))
    result = local.extract_local_video(
        video,
        config=PipelineConfig(min_duration_sec=600),
        ocr_backend=DummyOCR(),
    )
    assert result.skipped is False
    assert result.duration_sec == 605
    assert result.skip_reason is None


def test_probe_duration_late_video_start_zeroed_tail_ffprobe_zero_recovers_605(
    tmp_path: Path, monkeypatch
):
    """1A follow-up: Video starts ~8s after audio + zeroed final PreviousTagSize + ffprobe=0 -> 605s."""
    parts = [
        FLV_HEADER,
        _script_tag(0),
        _aac_seq_header(0),
        _aac_frame(0),
        _aac_frame(1000),
        _avc_seq_header(8_023),
        _avc_frame(8_023),
        _avc_frame(9_023),
        _aac_frame(604_000),
        _avc_frame(604_000),
        _avc_frame(604_990),
        _aac_frame(605_023),
    ]
    raw = b"".join(parts)
    video = tmp_path / "late_video_zeroed_tail.flv"
    video.write_bytes(_mutate_flv(raw, "zero_last_prev_tag_size"))

    _mock_ffprobe(
        monkeypatch,
        json.dumps({"format": {"duration": "0.000000", "start_time": "0.000000"}}),
    )

    assert ffmpeg.probe_duration(video) == 605


def _write_large_sparse_flv(
    dest: Path,
    *,
    head_timestamps_ms: list[int],
    tail_timestamps_ms: list[int],
    middle_offset: int,
    payload_size: int = 128 * 1024,
) -> None:
    """Write a >16 MiB FLV with real head/tail windows and a sparse middle gap."""
    payload = b"\x00" * payload_size
    head_parts = [FLV_HEADER, _script_tag(0), _avc_seq_header(head_timestamps_ms[0])]
    for ts in head_timestamps_ms:
        head_parts.append(_avc_frame(ts, payload_extra=payload))
    head_bytes = b"".join(head_parts)
    assert middle_offset >= len(head_bytes)

    tail_parts = [_avc_frame(ts, payload_extra=payload) for ts in tail_timestamps_ms]
    tail_bytes = b"".join(tail_parts)

    with dest.open("wb") as f:
        f.write(head_bytes)
        f.seek(middle_offset)
        f.write(tail_bytes)


def test_probe_duration_midfile_clock_reset_large_flv_raises(tmp_path: Path, monkeypatch):
    """R2: Mid-file clock reset outside head/tail windows with ffprobe=0 must fail."""
    video = tmp_path / "midfile_reset.flv"
    # 64 frames * ~128 KiB > 8 MiB per window; total ~40 MiB (> 16 MiB).
    # Head: 0..126s (~65.5 B/ms). Mid-file reset happens in sparse gap.
    # Tail: 12..138s (~65.5 B/ms). Apparent span=138s -> implied rate ~4.7x ref rate.
    head_ts = [i * 2000 for i in range(64)]
    tail_ts = [12_000 + i * 2000 for i in range(64)]
    _write_large_sparse_flv(
        video,
        head_timestamps_ms=head_ts,
        tail_timestamps_ms=tail_ts,
        middle_offset=32 * 1024 * 1024,
    )
    assert video.stat().st_size > 16 * 1024 * 1024

    _mock_ffprobe(
        monkeypatch,
        json.dumps({"format": {"duration": "0.000000", "start_time": "0.000000"}}),
    )

    with pytest.raises(ffmpeg.DurationProbeError, match="duration_probe_failed"):
        ffmpeg.probe_duration(video)


def test_probe_duration_uniform_bitrate_large_flv_recovers(tmp_path: Path, monkeypatch):
    """R2 control: Uniform-bitrate >16 MiB FLV with ffprobe=0 still recovers."""
    video = tmp_path / "uniform_large.flv"
    head_ts = [i * 2000 for i in range(64)]
    tail_ts = [512_000 + i * 2000 for i in range(64)]
    _write_large_sparse_flv(
        video,
        head_timestamps_ms=head_ts,
        tail_timestamps_ms=tail_ts,
        middle_offset=32 * 1024 * 1024,
    )
    assert video.stat().st_size > 16 * 1024 * 1024

    _mock_ffprobe(
        monkeypatch,
        json.dumps({"format": {"duration": "0.000000", "start_time": "0.000000"}}),
    )

    assert ffmpeg.probe_duration(video) == 638


def test_probe_duration_large_flv_unmeasurable_rate_raises(tmp_path: Path, monkeypatch):
    """R2 edge: >16 MiB FLV with zero time delta inside windows fails on recovery."""
    video = tmp_path / "unmeasurable_rate.flv"
    _write_large_sparse_flv(
        video,
        head_timestamps_ms=[0, 0],
        tail_timestamps_ms=[600_000, 600_000],
        middle_offset=20 * 1024 * 1024,
        payload_size=64,
    )
    assert video.stat().st_size > 16 * 1024 * 1024

    _mock_ffprobe(
        monkeypatch,
        json.dumps({"format": {"duration": "0.000000", "start_time": "0.000000"}}),
    )

    with pytest.raises(ffmpeg.DurationProbeError, match="implausible_span"):
        ffmpeg.probe_duration(video)


# ---------------------------------------------------------------------------
# 4. Real ffmpeg/ffprobe integration test reproducing the 6 stage-0 cases
# ---------------------------------------------------------------------------


def _patch_flv_for_repro(raw: bytes, offset_ms: int, last_rel_ms: int = 3_600_350) -> bytes:
    """Zero AMF duration, shift all media tags by offset_ms, and move last video tag to last_rel_ms."""
    buf = bytearray(raw)
    assert buf[:3] == b"FLV"
    data_offset = int.from_bytes(buf[5:9], "big")
    pos = data_offset + 4

    video_offsets: list[int] = []
    while pos + 11 <= len(buf):
        tag_type = buf[pos]
        data_size = int.from_bytes(buf[pos + 1 : pos + 4], "big")
        end = pos + 11 + data_size
        if end + 4 > len(buf):
            break
        if tag_type == 18:
            # Zero out AMF0 "duration" number property (key "duration" + type 0x00 + 8-byte float64)
            marker = b"\x00\x08duration\x00"
            idx = buf.find(marker, pos + 11, end)
            if idx != -1 and idx + len(marker) + 8 <= end:
                buf[idx + len(marker) : idx + len(marker) + 8] = struct.pack(">d", 0.0)
        elif tag_type in (8, 9):
            ts = (buf[pos + 7] << 24) | int.from_bytes(buf[pos + 4 : pos + 7], "big")
            new_ts = ts + offset_ms
            buf[pos + 4 : pos + 7] = (new_ts & 0xFFFFFF).to_bytes(3, "big")
            buf[pos + 7] = (new_ts >> 24) & 0xFF
            if tag_type == 9 and data_size >= 2 and buf[pos + 12] == 1:
                video_offsets.append(pos)
        pos = end + 4

    assert len(video_offsets) >= 2
    last_pos = video_offsets[-1]
    final_ts = offset_ms + last_rel_ms
    # Move last video NALU tag (and any trailing AVC EOS tag) to final_ts
    pos = last_pos
    while pos + 11 <= len(buf):
        tag_type = buf[pos]
        data_size = int.from_bytes(buf[pos + 1 : pos + 4], "big")
        end = pos + 11 + data_size
        if end + 4 > len(buf):
            break
        if tag_type == 9:
            buf[pos + 4 : pos + 7] = (final_ts & 0xFFFFFF).to_bytes(3, "big")
            buf[pos + 7] = (final_ts >> 24) & 0xFF
        pos = end + 4
    return bytes(buf)


def test_real_ffprobe_integration_six_repro_cases(tmp_path: Path):
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        pytest.skip("ffmpeg/ffprobe not installed")

    base_flv = tmp_path / "base.flv"
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x64:r=1:d=5",
            "-c:v",
            "libx264",
            "-bf",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "flv",
            str(base_flv),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    base_bytes = base_flv.read_bytes()

    for offset_ms in (0, 7_365_449):
        patched = _patch_flv_for_repro(base_bytes, offset_ms=offset_ms, last_rel_ms=3_600_350)
        intact_path = tmp_path / f"intact_{offset_ms}.flv"
        intact_path.write_bytes(patched)
        assert ffmpeg.probe_duration(intact_path) == 3600

        for mutation in ("drop_last_byte", "append_0x01", "zero_last_prev_tag_size"):
            mutated_path = tmp_path / f"repro_{offset_ms}_{mutation}.flv"
            mutated_path.write_bytes(_mutate_flv(patched, mutation))
            # Confirm raw ffprobe reproduces the 0-duration bug on all 6 mutated files
            raw_probe = subprocess.run(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=start_time,duration",
                    "-of",
                    "json",
                    str(mutated_path),
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            assert raw_probe.returncode == 0
            raw_dur = float(json.loads(raw_probe.stdout)["format"]["duration"])
            assert raw_dur == 0.0
            # Confirm probe_duration recovers ~3600s on all 6 cases
            assert ffmpeg.probe_duration(mutated_path) == 3600


@pytest.mark.parametrize("jump_ms", [3_000_000, 3_001_000])
def test_probe_duration_audio_forward_jump_does_not_inflate_recovery(
    tmp_path: Path, monkeypatch, jump_ms: int
):
    """A forward-jumping secondary track must not stretch the recovered span."""
    parts = [
        FLV_HEADER,
        _script_tag(0),
        _aac_seq_header(0),
        _avc_seq_header(0),
        _avc_frame(0),
        _aac_frame(0),
        _avc_frame(1000),
        _avc_frame(600_000),
        _aac_frame(600_500),
        _avc_frame(601_000),
        _aac_frame(jump_ms),
    ]
    video = tmp_path / "audio_jump.flv"
    video.write_bytes(_mutate_flv(b"".join(parts), "zero_last_prev_tag_size"))
    _mock_ffprobe(
        monkeypatch,
        json.dumps({"format": {"duration": "0.000000", "start_time": "0.000000"}}),
    )
    assert ffmpeg.probe_duration(video) == 601
