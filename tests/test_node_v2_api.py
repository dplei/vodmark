"""Phase 1D tests: v2 contract, bundled LOL policy, /v2/extract HTTP API, security, and Tier 2 isolation."""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from vodmark import __version__, ffmpeg
from vodmark.cli import build_parser
from vodmark.contract import (
    MAX_HUD_JPEG_BYTES,
    MAX_TIMELINE_ITEMS,
    MAX_V2_RESPONSE_BYTES,
    VOD_CONTRACT_VERSION,
    build_v2_extraction_response,
    validate_vod_reason,
    validate_vod_timeline,
    validate_vod_title,
)
from vodmark.ffmpeg import (
    DurationProbeError,
    PathNotAllowedError,
    PinnedMediaInput,
    VideoNotFoundError,
    open_pinned_media,
    terminate_subprocesses_for_cancel,
)
from vodmark.lol_policy import get_profile_policy
from vodmark.models import (
    AnalysisResult,
    ExtractionCancelledError,
    ExtractionTimeoutError,
    GameSegment,
    PipelineConfig,
)
from vodmark.server import VodmarkHTTPServer
from vodmark.sources import flv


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


def _http_post_raw(
    port: int, path: str, body: bytes, *, timeout: float = 5.0
) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _http_post_json(
    port: int, path: str, payload: Any, *, timeout: float = 5.0
) -> tuple[int, dict[str, Any]]:
    return _http_post_raw(
        port, path, json.dumps(payload).encode("utf-8"), timeout=timeout
    )


def _http_get(port: int, path: str, *, timeout: float = 5.0) -> tuple[int, dict[str, Any]]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _start_server(**kwargs: Any) -> tuple[VodmarkHTTPServer, int, threading.Thread]:
    server = VodmarkHTTPServer(("127.0.0.1", 0), **kwargs)
    _, port = server.server_address
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port, thread


def _stop_server(server: VodmarkHTTPServer, thread: threading.Thread) -> None:
    server.begin_shutdown()
    server.shutdown()
    server.wait_for_active_requests(timeout=3.0)
    server.server_close()
    thread.join(timeout=3.0)


def _make_noisy_hud_jpeg(rows: int, width: int = 1280, row_height: int = 320) -> bytes:
    """Create a multi-row high-entropy JPEG that is large before re-compression."""
    rng = os.urandom(width * row_height * rows * 3)
    img = Image.frombytes("RGB", (width, row_height * rows), rng)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _make_clean_hud_jpeg(rows: int, width: int = 480, row_height: int = 100) -> bytes:
    """Create a multi-row JPEG with distinct solid color per row for row-mapping checks."""
    colors = [(220, 20, 20), (20, 220, 20), (20, 20, 220), (220, 220, 20)]
    img = Image.new("RGB", (width, row_height * rows))
    for r in range(rows):
        strip = Image.new("RGB", (width, row_height), colors[r % len(colors)])
        img.paste(strip, (0, r * row_height))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Contract validation, timeline mapping & response size degradation
# ---------------------------------------------------------------------------


def test_contract_reason_title_and_timeline_validation() -> None:
    assert VOD_CONTRACT_VERSION == 2
    assert validate_vod_reason(None) is None
    assert validate_vod_reason("duration_below_threshold") == "duration_below_threshold"
    assert validate_vod_reason("vlm_upstream_502:retry.0-1") == "vlm_upstream_502:retry.0-1"

    for bad in ("", "a" * 65, "has space", "/rec/a.flv", "bad\nline", "中文原因"):
        with pytest.raises(ValueError):
            validate_vod_reason(bad)

    assert validate_vod_title(None) is None
    assert validate_vod_title("   ") is None
    assert validate_vod_title("  杰斯  ") == "杰斯"
    for bad_title in ("a\nb", "a\x00b", "a\u2028b", "a\u2029b", "x" * 65):
        with pytest.raises(ValueError):
            validate_vod_title(bad_title)

    valid_items = [
        {"start_sec": 0.0, "end_sec": 100.0, "title": None, "continues_from_prev_part": False, "continues_to_next_part": False},
        {"start_sec": 100.0, "end_sec": 200.0, "title": "塞拉斯", "continues_from_prev_part": False, "continues_to_next_part": True},
    ]
    normalized = validate_vod_timeline(valid_items)
    assert len(normalized) == 2
    assert normalized[1]["title"] == "塞拉斯"

    # Unsorted / degenerate / >128 rejected
    with pytest.raises(ValueError):
        validate_vod_timeline([
            {"start_sec": 200.0, "end_sec": 300.0},
            {"start_sec": 100.0, "end_sec": 150.0},
        ])
    with pytest.raises(ValueError):
        validate_vod_timeline([{"start_sec": 10.0, "end_sec": 10.0}])
    with pytest.raises(ValueError):
        validate_vod_timeline([{"start_sec": float(i), "end_sec": float(i + 1)} for i in range(MAX_TIMELINE_ITEMS + 1)])


def test_bundled_lol_policy_defaults_and_unknown_profile() -> None:
    policy = get_profile_policy("lol")
    assert policy is not None
    assert policy.profile == "lol"
    assert policy.extractor_version == "lol-1"
    assert policy.min_duration_sec == 600
    assert policy.coarse_step_sec == 120
    assert policy.total_timeout_sec == 40.0
    assert policy.max_hud_bytes == 100_000
    assert policy.min_remaining_budget_sec == 5.0
    cfg = policy.to_pipeline_config(workers=2, total_timeout_sec=38.0)
    assert cfg.v2 is True
    assert cfg.enable_vlm is False
    assert cfg.game == "lol"
    assert cfg.total_timeout_sec == 38.0
    assert get_profile_policy("dota2") is None


def test_timeline_drops_degenerate_segments_and_rebuilds_hud_row_mapping() -> None:
    # 3 segments: seg 1 is degenerate (start == end), seg 2 and seg 3 are valid.
    # HUD has 2 rows corresponding to seg 1 (red) and seg 3 (green).
    # Dropping seg 1 must crop HUD to keep ONLY row 2 (green) and map it to timeline_index 1.
    hud_bytes = _make_clean_hud_jpeg(rows=2, width=320, row_height=80)
    res = AnalysisResult(
        source="/secret/rec/vod.flv",
        source_type="local",
        duration_sec=1800,
        game="lol",
        segments=[
            GameSegment(index=1, start_sec=100, end_sec=100, sample_count=2),
            GameSegment(index=2, start_sec=300, end_sec=900, sample_count=5),
            GameSegment(index=3, start_sec=1100, end_sec=1750, sample_count=6, continues_to_next_part=True),
        ],
        hud_strips_count=2,
        hud_strip_segment_indices=[1, 3],
    )
    policy = get_profile_policy("lol")
    assert policy is not None
    body = build_v2_extraction_response(res, policy=policy, hud_jpeg_bytes=hud_bytes)
    assert body["version"] == 2
    assert body["status"] == "ready"
    assert "reason" not in body
    assert len(body["timeline"]) == 2
    assert body["timeline"][0]["start_sec"] == 300.0
    assert body["timeline"][0]["end_sec"] == 900.0
    assert body["timeline"][0]["title"] is None
    assert body["timeline"][1]["continues_to_next_part"] is True

    payload = body["payload"]
    assert payload["payload_version"] == 1
    assert payload["extractor_version"] == "lol-1"
    assert payload["hud_timeline_indices"] == [1]
    assert payload["hud_jpeg_base64"] is not None
    decoded = base64.b64decode(payload["hud_jpeg_base64"])
    with Image.open(io.BytesIO(decoded)) as img:
        assert img.size == (320, 80)
        r, g, b = img.convert("RGB").getpixel((160, 40))
        assert g > 150 and r < 80 and b < 80
    # Ensure no secret path leaked anywhere in serialized JSON
    raw = json.dumps(body, ensure_ascii=False)
    assert "/secret/rec/vod.flv" not in raw


def test_all_degenerate_or_too_many_segments_returns_invalid_timeline() -> None:
    policy = get_profile_policy("lol")
    assert policy is not None

    all_degen = AnalysisResult(
        source="/rec/a.flv",
        source_type="local",
        duration_sec=1000,
        segments=[GameSegment(index=1, start_sec=500, end_sec=500)],
    )
    resp = build_v2_extraction_response(all_degen, policy=policy, hud_jpeg_bytes=None)
    assert resp == {
        "version": 2,
        "status": "failed",
        "reason": "invalid_timeline",
        "timeline": [],
    }

    too_many = AnalysisResult(
        source="/rec/b.flv",
        source_type="local",
        duration_sec=5000,
        segments=[
            GameSegment(index=i + 1, start_sec=i * 10, end_sec=i * 10 + 5)
            for i in range(MAX_TIMELINE_ITEMS + 1)
        ],
    )
    resp2 = build_v2_extraction_response(too_many, policy=policy, hud_jpeg_bytes=None)
    assert resp2["status"] == "failed"
    assert resp2["reason"] == "invalid_timeline"
    assert resp2["timeline"] == []


def test_response_size_guard_degrades_recompress_then_strip_then_drop_hud() -> None:
    policy = get_profile_policy("lol")
    assert policy is not None
    res = AnalysisResult(
        source="/rec/big.flv",
        source_type="local",
        duration_sec=3600,
        segments=[GameSegment(index=1, start_sec=100, end_sec=1200, sample_count=10)],
        hud_strips_count=1,
        hud_strip_segment_indices=[1],
    )

    # 1) Oversize JPEG (> 512 KiB) that CAN be re-compressed under limit
    huge_hud = _make_noisy_hud_jpeg(rows=1, width=1600, row_height=480)
    assert len(huge_hud) > MAX_HUD_JPEG_BYTES
    resp = build_v2_extraction_response(res, policy=policy, hud_jpeg_bytes=huge_hud)
    raw = json.dumps(resp, ensure_ascii=False).encode("utf-8")
    assert resp["status"] == "ready"
    assert len(raw) <= MAX_V2_RESPONSE_BYTES
    assert resp["payload"]["hud_jpeg_base64"] is not None
    assert len(base64.b64decode(resp["payload"]["hud_jpeg_base64"])) <= MAX_HUD_JPEG_BYTES

    # 2) Extreme 12-row noisy HUD that even at 480px/q45 exceeds a tight response limit -> drops HUD, keeps timeline
    extreme_hud = _make_noisy_hud_jpeg(rows=12, width=960, row_height=240)
    res12 = AnalysisResult(
        source="/rec/big12.flv",
        source_type="local",
        duration_sec=3600,
        segments=[GameSegment(index=i + 1, start_sec=i * 200, end_sec=i * 200 + 150) for i in range(12)],
        hud_strips_count=12,
        hud_strip_segment_indices=list(range(1, 13)),
    )
    resp_dropped = build_v2_extraction_response(
        res12,
        policy=policy,
        hud_jpeg_bytes=extreme_hud,
        max_response_bytes=8 * 1024,
        max_hud_jpeg_bytes=4 * 1024,
    )
    raw_dropped = json.dumps(resp_dropped, ensure_ascii=False).encode("utf-8")
    assert resp_dropped["status"] == "ready"
    assert len(resp_dropped["timeline"]) == 12
    assert len(raw_dropped) <= 8 * 1024
    assert resp_dropped["payload"]["hud_jpeg_base64"] is None
    assert resp_dropped["payload"]["hud_timeline_indices"] == []
    assert "diagnostics" not in resp_dropped["payload"]
    assert "segment_meta" not in resp_dropped["payload"]


# ---------------------------------------------------------------------------
# 2. Tier 2 HTTP API: request validation, security, allowed_dir, slow body
# ---------------------------------------------------------------------------


def test_v2_forbids_file_access_when_allowed_dir_unset_while_v1_and_health_work(tmp_path: Path) -> None:
    video = tmp_path / "sample.mp4"
    video.write_bytes(b"placeholder")

    def fake_extract(vpath: Any, **kwargs: Any) -> AnalysisResult:
        return AnalysisResult(
            source=str(vpath),
            source_type="local",
            duration_sec=1200,
            segments=[GameSegment(index=1, start_sec=100, end_sec=800, sample_count=4)],
        )

    server, port, thread = _start_server(
        allowed_dir=None,
        ocr_backend=_FakeClockOCR({}),
        extract_fn=fake_extract,
    )
    try:
        st_h, body_h = _http_get(port, "/health")
        assert st_h == 200 and body_h == {"status": "ok", "version": __version__}

        # v2 MUST reject when allowed_dir is not configured
        st_v2, body_v2 = _http_post_json(
            port, "/v2/extract", {"video_path": str(video), "profile": "lol"}
        )
        assert st_v2 == 200
        assert body_v2 == {
            "version": 2,
            "status": "failed",
            "reason": "path_not_allowed",
            "timeline": [],
        }

        # v1 MUST still work as before when allowed_dir is None
        st_v1, body_v1 = _http_post_json(
            port, "/v1/extract", {"video_path": str(video), "game": "lol"}
        )
        assert st_v1 == 200
        assert body_v1["schema_version"] == "1.0"
        assert len(body_v1["segments"]) == 1
    finally:
        _stop_server(server, thread)


def test_v2_request_validation_400_413_slow_body_and_extra_fields(tmp_path: Path) -> None:
    rec = tmp_path / "rec"
    rec.mkdir()
    server, port, thread = _start_server(
        allowed_dir=rec,
        ocr_backend=_FakeClockOCR({}),
        body_read_timeout_sec=0.4,
    )
    try:
        # 1) Invalid JSON -> 400
        st, _ = _http_post_raw(port, "/v2/extract", b"{not-json")
        assert st == 400

        # 2) Duplicate keys -> 400
        st, _ = _http_post_raw(
            port,
            "/v2/extract",
            b'{"video_path":"/a","video_path":"/b","profile":"lol"}',
        )
        assert st == 400

        # 3) Extra / forbidden fields (old algorithm params or credentials) -> 400
        for extra in (
            {"video_path": str(rec / "a.mp4"), "profile": "lol", "min_duration_sec": 10},
            {"video_path": str(rec / "a.mp4"), "profile": "lol", "api_key": "sk-secret"},
            {"video_path": str(rec / "a.mp4"), "profile": "lol", "model": "gpt-4o"},
        ):
            st, _ = _http_post_json(port, "/v2/extract", extra)
            assert st == 400

        # 4) Oversize body (> 64 KiB) -> 413
        oversize = b'{"video_path":"' + (b"a" * (65 * 1024)) + b'","profile":"lol"}'
        st, _ = _http_post_raw(port, "/v2/extract", oversize)
        assert st == 413

        # 5) Unsupported profile -> 200 + failed/unsupported_profile
        st, body = _http_post_json(
            port, "/v2/extract", {"video_path": str(rec / "a.mp4"), "profile": "dota2"}
        )
        assert st == 200
        assert body == {
            "version": 2,
            "status": "failed",
            "reason": "unsupported_profile",
            "timeline": [],
        }

        # 6) Slowloris body read past absolute deadline -> 400 promptly
        t0 = time.monotonic()
        with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
            sock.sendall(
                b"POST /v2/extract HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Length: 200\r\n"
                b"Content-Type: application/json\r\n\r\n"
                b'{"video_path":'
            )
            # Drip 1 byte every 0.15s -> must still hit absolute 0.4s deadline
            resp_chunks = []
            sock.settimeout(2.0)
            for _ in range(5):
                time.sleep(0.12)
                try:
                    sock.sendall(b" ")
                except OSError:
                    break
            while True:
                try:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    resp_chunks.append(chunk)
                except OSError:
                    break
        elapsed = time.monotonic() - t0
        raw_resp = b"".join(resp_chunks)
        assert elapsed < 1.8
        assert b"400" in raw_resp.splitlines()[0]
    finally:
        _stop_server(server, thread)


# ---------------------------------------------------------------------------
# 3. Path pinning, symlink escape, FIFO non-blocking, replacement race,
#    and ffmpeg/ffprobe playlist & indirect read rejection (real subprocess)
# ---------------------------------------------------------------------------


def test_pinned_media_blocks_escape_fifo_and_survives_replacement_race(tmp_path: Path) -> None:
    allowed = tmp_path / "rec"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()

    secret = outside / "secret.mp4"
    secret.write_bytes(b"SECRET_OUTSIDE_CONTENT")

    good = allowed / "good.mp4"
    good.write_bytes(b"ORIGINAL_PINNED_BYTES")

    # Symlink escaping allowed_dir -> PathNotAllowedError
    escape_link = allowed / "escape.mp4"
    escape_link.symlink_to(secret)
    with pytest.raises(PathNotAllowedError):
        open_pinned_media(str(escape_link), allowed)

    # Relative path -> PathNotAllowedError
    with pytest.raises(PathNotAllowedError):
        open_pinned_media("good.mp4", allowed)

    # Directory -> PathNotAllowedError
    with pytest.raises(PathNotAllowedError):
        open_pinned_media(str(allowed), allowed)

    # Missing file -> VideoNotFoundError
    with pytest.raises(VideoNotFoundError):
        open_pinned_media(str(allowed / "missing.mp4"), allowed)

    # FIFO (named pipe) -> must fail immediately without hanging!
    fifo = allowed / "hang.mp4"
    os.mkfifo(fifo)
    t0 = time.monotonic()
    with pytest.raises(PathNotAllowedError):
        open_pinned_media(str(fifo), allowed)
    assert time.monotonic() - t0 < 1.0

    # Symlink staying INSIDE allowed_dir -> allowed
    inner_link = allowed / "inner.mp4"
    inner_link.symlink_to(good)
    with open_pinned_media(str(inner_link), allowed) as pinned:
        assert pinned.pread(21, 0) == b"ORIGINAL_PINNED_BYTES"

        # Replacement race: unlink good.mp4 and replace with symlink to outside secret!
        good.unlink()
        good.symlink_to(secret)
        # Pinned FD STILL reads original inode, NOT secret!
        assert pinned.pread(21, 0) == b"ORIGINAL_PINNED_BYTES"


def test_real_ffmpeg_rejects_playlists_and_reads_pinned_mp4_and_sparse_flv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg/ffprobe unavailable")
    encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], timeout=5)
    if b"libx264 " not in encoders:
        pytest.skip("libx264 unavailable")

    rec = tmp_path / "rec"
    rec.mkdir()

    # Create real small mp4 and flv inside rec
    real_mp4 = rec / "real.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi",
            "-i", "testsrc2=size=320x180:rate=5",
            "-t", "4", "-c:v", "libx264", "-preset", "ultrafast",
            str(real_mp4),
        ],
        check=True,
        timeout=15,
    )
    real_flv = rec / "real.flv"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi",
            "-i", "testsrc2=size=320x180:rate=5",
            "-t", "10", "-c:v", "libx264", "-preset", "ultrafast", "-g", "10",
            "-flvflags", "no_duration_filesize",
            str(real_flv),
        ],
        check=True,
        timeout=15,
    )

    # Malicious playlists disguised with video extensions
    evil_m3u8 = rec / "evil.m3u8"
    evil_m3u8.write_text(
        f"#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:5\n#EXTINF:4.0,\n{real_mp4.name}\n#EXT-X-ENDLIST\n"
    )
    evil_concat = rec / "evil_concat.mp4"
    evil_concat.write_text(f"ffconcat version 1.0\nfile '{real_mp4.name}'\n")

    # Playlists must be rejected before probing indirect targets
    for evil in (evil_m3u8, evil_concat):
        with open_pinned_media(str(evil), rec) as pinned:
            with pytest.raises(DurationProbeError):
                ffmpeg.probe_duration(pinned, timeout_sec=5.0)

    # Real pinned MP4 works even after file is unlinked!
    with open_pinned_media(str(real_mp4), rec) as pinned:
        real_mp4.unlink()
        assert ffmpeg.probe_duration(pinned, timeout_sec=5.0) == 4
        out_jpg = tmp_path / "mp4_frame.jpg"
        assert ffmpeg.extract_frame(pinned, 1, out_jpg, timeout_sec=5.0) is True
        assert out_jpg.is_file()

    # Real pinned FLV works with bounded duration scan AND SparseFLV!
    monkeypatch.setattr(flv, "_MIN_SIZE", 1)
    monkeypatch.setattr(flv, "_WINDOW", max(4096, real_flv.stat().st_size // 2))
    with open_pinned_media(str(real_flv), rec) as pinned:
        flv_dur = ffmpeg.probe_duration(pinned, timeout_sec=5.0)
        assert 9 <= flv_dur <= 10
        reader, reason = flv.SparseFLV.open_with_reason(pinned, flv_dur)
        assert reader is not None and reason is None
        mini = tmp_path / "mini.flv"
        ts = reader.sample(6, mini)
        assert ts is not None
        out_jpg2 = tmp_path / "flv_frame.jpg"
        assert ffmpeg.extract_frame(mini, 0, out_jpg2, timeout_sec=5.0, restrict_input=True, input_format="flv") is True
        assert out_jpg2.is_file()


# ---------------------------------------------------------------------------
# 4. Tier 2 HTTP /v2/extract status matrix, 1C pipeline, diagnostics redaction
# ---------------------------------------------------------------------------


def test_v2_extract_status_matrix_and_redaction(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    rec = tmp_path / "secret_rec_dir"
    rec.mkdir()
    video = rec / "streamer_private_name.mp4"
    video.write_bytes(b"placeholder")

    mode: dict[str, Any] = {"kind": "ready"}
    hud_bytes = _make_clean_hud_jpeg(rows=1, width=320, row_height=80)

    def fake_extract(vpath: Any, **kwargs: Any) -> AnalysisResult:
        cfg: PipelineConfig = kwargs["config"]
        assert cfg.v2 is True
        assert cfg.enable_vlm is False
        assert isinstance(vpath, PinnedMediaInput)
        k = mode["kind"]
        if k == "ready":
            hud_out = kwargs.get("hud_out")
            if hud_out:
                Path(hud_out).write_bytes(hud_bytes)
            return AnalysisResult(
                source=str(video),
                source_type="local",
                duration_sec=1800,
                game="lol",
                segments=[
                    GameSegment(index=1, start_sec=120, end_sec=1200, sample_count=8, continues_to_next_part=True)
                ],
                hud_image_path=str(hud_out) if hud_out else None,
                hud_strips_count=1,
                hud_strip_segment_indices=[1],
                effective_step_sec=120,
                planned_samples=15,
                attempted_samples=15,
                successful_samples=15,
            )
        if k == "partial_ready":
            res = AnalysisResult(
                source=str(video),
                source_type="local",
                duration_sec=3600,
                game="lol",
                segments=[GameSegment(index=1, start_sec=300, end_sec=1500, sample_count=4)],
                partial=True,
                partial_reasons=["refinement_timeout"],
            )
            return res
        if k == "skipped_short":
            return AnalysisResult(
                source=str(video),
                source_type="local",
                duration_sec=120,
                skipped=True,
                skip_reason="duration_below_threshold",
            )
        if k == "skipped_no_match":
            return AnalysisResult(
                source=str(video),
                source_type="local",
                duration_sec=1800,
                segments=[],
            )
        if k == "insufficient_coverage":
            return AnalysisResult(
                source=str(video),
                source_type="local",
                duration_sec=1800,
                segments=[],
                partial=True,
                partial_reasons=["insufficient_coverage"],
                failure_reason="insufficient_coverage",
            )
        if k == "duration_probe_failed":
            raise DurationProbeError(f"duration_probe_failed: {video}")
        if k == "budget_exhausted":
            raise ExtractionTimeoutError("extract_budget_exhausted: no successful coarse samples (coarse_scan_timeout).")
        if k == "circuit_breaker":
            raise ExtractionTimeoutError("extract_budget_exhausted: no successful coarse samples (coarse_circuit_breaker).")
        if k == "internal_error":
            raise RuntimeError(f"boom on {video} with secret_token")
        raise AssertionError(f"unexpected mode {k}")

    caplog.set_level(logging.INFO)
    server, port, thread = _start_server(
        allowed_dir=rec,
        ocr_backend=_FakeClockOCR({}),
        extract_fn=fake_extract,
    )
    try:
        # ready
        st, body = _http_post_json(port, "/v2/extract", {"video_path": str(video), "profile": "lol"})
        assert st == 200
        assert body["version"] == 2
        assert body["status"] == "ready"
        assert "reason" not in body
        assert body["timeline"] == [
            {
                "start_sec": 120.0,
                "end_sec": 1200.0,
                "title": None,
                "continues_from_prev_part": False,
                "continues_to_next_part": True,
            }
        ]
        assert body["payload"]["hud_timeline_indices"] == [0]
        assert body["payload"]["hud_jpeg_base64"] is not None

        # partial ready -> 200 + ready + partial_budget_degraded (NEVER 504!)
        mode["kind"] = "partial_ready"
        st, body = _http_post_json(port, "/v2/extract", {"video_path": str(video), "profile": "lol"})
        assert st == 200
        assert body["status"] == "ready"
        assert body["reason"] == "partial_budget_degraded"
        assert len(body["timeline"]) == 1

        # skipped short
        mode["kind"] = "skipped_short"
        st, body = _http_post_json(port, "/v2/extract", {"video_path": str(video), "profile": "lol"})
        assert st == 200
        assert body == {"version": 2, "status": "skipped", "reason": "duration_below_threshold", "timeline": []}

        # skipped no match
        mode["kind"] = "skipped_no_match"
        st, body = _http_post_json(port, "/v2/extract", {"video_path": str(video), "profile": "lol"})
        assert st == 200
        assert body == {"version": 2, "status": "skipped", "reason": "no_matches_detected", "timeline": []}

        # insufficient coverage
        mode["kind"] = "insufficient_coverage"
        st, body = _http_post_json(port, "/v2/extract", {"video_path": str(video), "profile": "lol"})
        assert st == 200
        assert body == {"version": 2, "status": "failed", "reason": "insufficient_coverage", "timeline": []}

        # duration_probe_failed
        mode["kind"] = "duration_probe_failed"
        st, body = _http_post_json(port, "/v2/extract", {"video_path": str(video), "profile": "lol"})
        assert st == 200
        assert body == {"version": 2, "status": "failed", "reason": "duration_probe_failed", "timeline": []}

        # budget_exhausted
        mode["kind"] = "budget_exhausted"
        st, body = _http_post_json(port, "/v2/extract", {"video_path": str(video), "profile": "lol"})
        assert st == 200
        assert body == {"version": 2, "status": "failed", "reason": "extract_budget_exhausted", "timeline": []}

        # circuit_breaker
        mode["kind"] = "circuit_breaker"
        st, body = _http_post_json(port, "/v2/extract", {"video_path": str(video), "profile": "lol"})
        assert st == 200
        assert body == {"version": 2, "status": "failed", "reason": "coarse_circuit_breaker", "timeline": []}

        # internal_error
        mode["kind"] = "internal_error"
        st, body = _http_post_json(port, "/v2/extract", {"video_path": str(video), "profile": "lol"})
        assert st == 200
        assert body == {"version": 2, "status": "failed", "reason": "internal_error", "timeline": []}

        # Verify NO local video path or secret_rec_dir leaked in logs!
        assert "secret_rec_dir" not in caplog.text
        assert "streamer_private_name.mp4" not in caplog.text
        assert "secret_token" not in caplog.text
    finally:
        _stop_server(server, thread)


# ---------------------------------------------------------------------------
# 5. Tier 2 Concurrency, queue budget, in-flight cap, disconnect cancel,
#    isolated subprocess kill, and shutdown cleanup
# ---------------------------------------------------------------------------


def test_v2_queue_budget_and_inflight_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rec = tmp_path / "rec"
    rec.mkdir()
    video = rec / "v.mp4"
    video.write_bytes(b"placeholder")

    # Patch LOL policy budget to a short testable window (total=1.0s, min_remaining=0.6s -> max queue wait 0.4s)
    from vodmark import lol_policy
    orig_policy = lol_policy.LOL_V2_POLICY
    fast_policy = lol_policy.ProfilePolicy(
        profile=orig_policy.profile,
        extractor_version=orig_policy.extractor_version,
        min_duration_sec=orig_policy.min_duration_sec,
        coarse_step_sec=orig_policy.coarse_step_sec,
        total_timeout_sec=1.0,
        max_hud_bytes=orig_policy.max_hud_bytes,
        min_remaining_budget_sec=0.6,
    )
    monkeypatch.setattr(lol_policy, "LOL_V2_POLICY", fast_policy)
    monkeypatch.setattr(lol_policy, "_POLICIES", {"lol": fast_policy})

    started = threading.Event()
    release = threading.Event()

    def slow_extract(vpath: Any, **kwargs: Any) -> AnalysisResult:
        started.set()
        release.wait(timeout=3.0)
        return AnalysisResult(
            source="",
            source_type="local",
            duration_sec=1200,
            segments=[GameSegment(index=1, start_sec=100, end_sec=500)],
        )

    server, port, thread = _start_server(
        allowed_dir=rec,
        max_concurrency=1,
        max_inflight=2,
        ocr_backend=_FakeClockOCR({}),
        extract_fn=slow_extract,
    )
    try:
        r1_out: list[tuple[int, dict[str, Any]]] = []
        r2_out: list[tuple[int, dict[str, Any]]] = []

        t1 = threading.Thread(
            target=lambda: r1_out.append(
                _http_post_json(port, "/v2/extract", {"video_path": str(video), "profile": "lol"})
            )
        )
        t1.start()
        assert started.wait(timeout=2.0)

        # 2nd request enters queue (inflight=2); 3rd request exceeds max_inflight=2 -> immediate 503
        t2 = threading.Thread(
            target=lambda: r2_out.append(
                _http_post_json(port, "/v2/extract", {"video_path": str(video), "profile": "lol"})
            )
        )
        t2.start()
        time.sleep(0.08)

        st3, _ = _http_post_json(port, "/v2/extract", {"video_path": str(video), "profile": "lol"})
        assert st3 == 503

        # 2nd request should fast-fail after ~0.4s because remaining budget < 0.6s
        t2.join(timeout=2.0)
        assert len(r2_out) == 1
        assert r2_out[0][0] == 200
        assert r2_out[0][1] == {
            "version": 2,
            "status": "failed",
            "reason": "extract_budget_exhausted",
            "timeline": [],
        }

        release.set()
        t1.join(timeout=2.0)
        assert r1_out[0][0] == 200
        assert r1_out[0][1]["status"] == "ready"
    finally:
        release.set()
        _stop_server(server, thread)


def test_v2_client_disconnect_cancels_only_that_request_subprocess_not_sibling(tmp_path: Path) -> None:
    """Tier 2: two concurrent requests spawn real subprocesses; disconnecting req1 kills ONLY req1's process."""
    rec = tmp_path / "rec"
    rec.mkdir()
    v1 = rec / "v1.mp4"
    v2 = rec / "v2.mp4"
    v1.write_bytes(b"a")
    v2.write_bytes(b"b")

    req1_started = threading.Event()
    req2_started = threading.Event()
    req2_release = threading.Event()
    req1_cancelled = threading.Event()
    procs: dict[str, subprocess.Popen[Any]] = {}

    def run_real_subproc(vpath: Any, **kwargs: Any) -> AnalysisResult:
        cancel_event: threading.Event | None = kwargs.get("cancel_event")
        assert cancel_event is not None
        # Distinguish req1 vs req2 by first byte of pinned file
        tag = "req1" if vpath.pread(1, 0) == b"a" else "req2"
        proc = subprocess.Popen(
            ["python3", "-c", "import time; time.sleep(30)"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        assert ffmpeg._register_or_cancel(proc, cancel_event)
        procs[tag] = proc
        try:
            if tag == "req1":
                req1_started.set()
                try:
                    ffmpeg._wait_process(proc, timeout_sec=10.0, cancel_event=cancel_event, label="req1")
                except ExtractionCancelledError:
                    req1_cancelled.set()
                    raise
            else:
                req2_started.set()
                req2_release.wait(timeout=5.0)
                assert not cancel_event.is_set(), "Sibling request cancel_event must not be affected!"
                assert proc.poll() is None, "Sibling request subprocess must still be alive!"
                ffmpeg._reap_process(proc)
                return AnalysisResult(
                    source="",
                    source_type="local",
                    duration_sec=1200,
                    segments=[GameSegment(index=1, start_sec=100, end_sec=600)],
                )
        finally:
            ffmpeg._unregister_proc(proc, cancel_event)
        raise AssertionError("unreachable")

    server, port, thread = _start_server(
        allowed_dir=rec,
        max_concurrency=2,
        ocr_backend=_FakeClockOCR({}),
        extract_fn=run_real_subproc,
    )
    try:
        # Start req2 normally in background
        req2_res: list[tuple[int, dict[str, Any]]] = []
        t2 = threading.Thread(
            target=lambda: req2_res.append(
                _http_post_json(port, "/v2/extract", {"video_path": str(v2), "profile": "lol"})
            )
        )
        t2.start()
        assert req2_started.wait(timeout=3.0)

        # Start req1 over raw socket and abruptly disconnect it!
        body1 = json.dumps({"video_path": str(v1), "profile": "lol"}).encode("utf-8")
        sock1 = socket.create_connection(("127.0.0.1", port), timeout=3.0)
        sock1.sendall(
            f"POST /v2/extract HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {len(body1)}\r\n"
            f"Content-Type: application/json\r\n\r\n".encode("ascii")
            + body1
        )
        assert req1_started.wait(timeout=3.0)
        sock1.close()

        # req1 must cancel & reap its subprocess quickly
        assert req1_cancelled.wait(timeout=3.0)
        assert procs["req1"].poll() is not None

        # req2 must STILL be alive and finish cleanly with 200 ready!
        assert procs["req2"].poll() is None
        req2_release.set()
        t2.join(timeout=3.0)
        assert req2_res == [
            (
                200,
                {
                    "version": 2,
                    "status": "ready",
                    "timeline": [
                        {
                            "start_sec": 100.0,
                            "end_sec": 600.0,
                            "title": None,
                            "continues_from_prev_part": False,
                            "continues_to_next_part": False,
                        }
                    ],
                    "payload": req2_res[0][1]["payload"],
                },
            )
        ]
    finally:
        req2_release.set()
        _stop_server(server, thread)


def test_v2_shutdown_returns_503_and_preserves_cli_serve_defaults(tmp_path: Path) -> None:
    rec = tmp_path / "rec"
    rec.mkdir()
    server, port, thread = _start_server(allowed_dir=rec, ocr_backend=_FakeClockOCR({}))
    try:
        server.begin_shutdown()
        st, _ = _http_post_json(
            port, "/v2/extract", {"video_path": str(rec / "x.mp4"), "profile": "lol"}
        )
        assert st == 503
    finally:
        _stop_server(server, thread)

    parser = build_parser()
    defaults = parser.parse_args(["serve"])
    assert defaults.host == "127.0.0.1"
    assert defaults.port == 8090
    assert defaults.workers == 2
    assert defaults.max_concurrency == 2
    assert defaults.allowed_dir is None


def test_v2_vs_v1_short_clip_continuation_and_zero_outbound_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tier 2: real extract_local_video over HTTP compares v2 short-clip continuation vs v1 skip, with zero outbound calls."""
    from vodmark.sources import local

    rec = tmp_path / "rec"
    rec.mkdir()
    video = rec / "short_cont.mp4"
    video.write_bytes(b"placeholder")

    # 240s clip (< 600s threshold) continuing a match from previous part (clock at 1200s+ts)
    clock_by_ts = {ts: 1200 + ts for ts in range(0, 240)}

    def fake_extract_frame(
        vpath: Any, ts: int, out_path: str | Path, timeout_sec: float = 10.0, **kwargs: Any
    ) -> bool:
        _make_frame(out_path, ts, in_game=(ts <= 200))
        return True

    monkeypatch.setattr(local, "probe_duration", lambda *a, **kw: 240)
    monkeypatch.setattr(local, "extract_frame", fake_extract_frame)

    # Guard against any VLM / outbound HTTP call inside the server
    def fail_vlm(*a: Any, **kw: Any) -> Any:
        raise AssertionError("Node /v2/extract must never invoke VLM or external calls")

    monkeypatch.setattr("vodmark.sources.local.identify_lol_champions", fail_vlm)

    server, port, thread = _start_server(
        allowed_dir=rec,
        max_concurrency=1,
        ocr_backend=_FakeClockOCR(clock_by_ts),
    )
    try:
        # v1 skips 240s clip (< 600s)
        st1, b1 = _http_post_json(
            port, "/v1/extract", {"video_path": str(video), "game": "lol"}
        )
        assert st1 == 200
        assert b1["schema_version"] == "1.0"
        assert b1["skipped"] is True

        # v2 detects continuation from previous part and returns ready!
        st2, b2 = _http_post_json(
            port, "/v2/extract", {"video_path": str(video), "profile": "lol"}
        )
        assert st2 == 200
        assert b2["version"] == 2
        assert b2["status"] == "ready"
        assert len(b2["timeline"]) == 1
        assert b2["timeline"][0]["continues_from_prev_part"] is True
        assert b2["timeline"][0]["title"] is None
        assert b2["payload"]["extractor_version"] == "lol-1"
    finally:
        _stop_server(server, thread)


def test_v2_exception_releases_concurrency_slot_and_closes_pinned_fd(tmp_path: Path) -> None:
    rec = tmp_path / "rec"
    rec.mkdir()
    video = rec / "err.mp4"
    video.write_bytes(b"placeholder")

    seen_pinned: list[PinnedMediaInput] = []
    calls = 0

    def flaky_extract(vpath: Any, **kwargs: Any) -> AnalysisResult:
        nonlocal calls
        calls += 1
        assert isinstance(vpath, PinnedMediaInput)
        seen_pinned.append(vpath)
        if calls == 1:
            raise RuntimeError("transient boom")
        return AnalysisResult(
            source="",
            source_type="local",
            duration_sec=1200,
            segments=[GameSegment(index=1, start_sec=100, end_sec=700)],
        )

    server, port, thread = _start_server(
        allowed_dir=rec,
        max_concurrency=1,
        ocr_backend=_FakeClockOCR({}),
        extract_fn=flaky_extract,
    )
    try:
        st1, b1 = _http_post_json(port, "/v2/extract", {"video_path": str(video), "profile": "lol"})
        assert st1 == 200
        assert b1 == {"version": 2, "status": "failed", "reason": "internal_error", "timeline": []}
        assert seen_pinned[0]._closed is True

        # Slot must be released so next request succeeds immediately!
        st2, b2 = _http_post_json(port, "/v2/extract", {"video_path": str(video), "profile": "lol"})
        assert st2 == 200
        assert b2["status"] == "ready"
        assert seen_pinned[1]._closed is True
    finally:
        _stop_server(server, thread)


# ---------------------------------------------------------------------------
# 6. First-review rework regressions (A-E)
# ---------------------------------------------------------------------------


def _http_post_raw_bytes(
    port: int, path: str, body: bytes, *, timeout: float = 5.0
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers.items()), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()), exc.read()


def test_v2_frozen_allowed_root_blocks_root_and_ancestor_replacement_and_preserves_v1(
    tmp_path: Path,
) -> None:
    """Item A: freeze startup root identity (dev/ino); block root/ancestor swaps; fail closed if unavailable."""
    parent = tmp_path / "mount_parent"
    rec = parent / "rec"
    outside = tmp_path / "outside"
    evil_parent = tmp_path / "evil_parent"
    rec.mkdir(parents=True)
    outside.mkdir()
    (evil_parent / "rec").mkdir(parents=True)

    good = rec / "good.mp4"
    good.write_bytes(b"INSIDE_GOOD")
    inner_link = rec / "inner_link.mp4"
    inner_link.symlink_to(good)

    outside_file = outside / "good.mp4"
    outside_file.write_bytes(b"OUTSIDE_SECRET")
    (evil_parent / "rec" / "good.mp4").write_bytes(b"EVIL_ANCESTOR_SECRET")

    read_payloads: list[bytes] = []

    def inspect_extract(vpath: Any, **kwargs: Any) -> AnalysisResult:
        if isinstance(vpath, PinnedMediaInput):
            read_payloads.append(vpath.pread(64, 0))
        return AnalysisResult(
            source="",
            source_type="local",
            duration_sec=1200,
            segments=[GameSegment(index=1, start_sec=100, end_sec=700)],
        )

    server, port, thread = _start_server(
        allowed_dir=rec,
        ocr_backend=_FakeClockOCR({}),
        extract_fn=inspect_extract,
    )
    try:
        # Baseline: regular file and valid inner symlink both work
        st, body = _http_post_json(port, "/v2/extract", {"video_path": str(good), "profile": "lol"})
        assert st == 200 and body["status"] == "ready"
        st, body = _http_post_json(
            port, "/v2/extract", {"video_path": str(inner_link), "profile": "lol"}
        )
        assert st == 200 and body["status"] == "ready"
        assert read_payloads == [b"INSIDE_GOOD", b"INSIDE_GOOD"]

        # 1) Rename original root and replace with symlink to outside -> MUST block!
        rec_old = parent / "rec_old"
        rec.rename(rec_old)
        rec.symlink_to(outside)
        st, body = _http_post_json(port, "/v2/extract", {"video_path": str(good), "profile": "lol"})
        assert st == 200
        assert body == {"version": 2, "status": "failed", "reason": "path_not_allowed", "timeline": []}
        assert len(read_payloads) == 2

        # 2) Replace root with a brand-new regular directory -> MUST block!
        rec.unlink()
        rec.mkdir()
        (rec / "good.mp4").write_bytes(b"NEW_DIR_IMPERSONATOR")
        st, body = _http_post_json(port, "/v2/extract", {"video_path": str(good), "profile": "lol"})
        assert st == 200
        assert body == {"version": 2, "status": "failed", "reason": "path_not_allowed", "timeline": []}
        assert len(read_payloads) == 2

        # Restore original root -> works again
        shutil.rmtree(rec)
        rec_old.rename(rec)
        st, body = _http_post_json(port, "/v2/extract", {"video_path": str(good), "profile": "lol"})
        assert st == 200 and body["status"] == "ready"
        assert len(read_payloads) == 3

        # 3) Replace ancestor directory with symlink to evil_parent -> MUST block!
        parent_old = tmp_path / "mount_parent_old"
        parent.rename(parent_old)
        parent.symlink_to(evil_parent)
        st, body = _http_post_json(port, "/v2/extract", {"video_path": str(good), "profile": "lol"})
        assert st == 200
        assert body == {"version": 2, "status": "failed", "reason": "path_not_allowed", "timeline": []}
        assert len(read_payloads) == 3

        # 4) Replace ancestor directory with a new regular directory -> MUST block!
        parent.unlink()
        (parent / "rec").mkdir(parents=True)
        (parent / "rec" / "good.mp4").write_bytes(b"NEW_ANCESTOR_IMPERSONATOR")
        st, body = _http_post_json(port, "/v2/extract", {"video_path": str(good), "profile": "lol"})
        assert st == 200
        assert body == {"version": 2, "status": "failed", "reason": "path_not_allowed", "timeline": []}
        assert len(read_payloads) == 3

        # Restore original ancestor -> inner file replacement contrast
        shutil.rmtree(parent)
        parent_old.rename(parent)
        good.unlink()
        good.symlink_to(outside_file)
        st, body = _http_post_json(port, "/v2/extract", {"video_path": str(good), "profile": "lol"})
        assert st == 200
        assert body == {"version": 2, "status": "failed", "reason": "path_not_allowed", "timeline": []}
        good.unlink()
        good.write_bytes(b"INSIDE_GOOD_2")
        st, body = _http_post_json(port, "/v2/extract", {"video_path": str(good), "profile": "lol"})
        assert st == 200 and body["status"] == "ready"
        assert read_payloads[-1] == b"INSIDE_GOOD_2"
    finally:
        _stop_server(server, thread)

    # 5) Unavailable allowed_dir at startup -> server starts for v1/health, v2 fails closed
    missing_root = tmp_path / "not_mounted_yet"
    server2, port2, thread2 = _start_server(
        allowed_dir=missing_root,
        ocr_backend=_FakeClockOCR({}),
        extract_fn=inspect_extract,
    )
    try:
        st_h, _ = _http_get(port2, "/health")
        assert st_h == 200

        # Even if directory is created after startup, v2 must remain fail-closed while v1 works
        missing_root.mkdir()
        late_vid = missing_root / "late.mp4"
        late_vid.write_bytes(b"LATE")

        st_v2, b_v2 = _http_post_json(
            port2, "/v2/extract", {"video_path": str(late_vid), "profile": "lol"}
        )
        assert st_v2 == 200
        assert b_v2 == {"version": 2, "status": "failed", "reason": "path_not_allowed", "timeline": []}

        st_v1, b_v1 = _http_post_json(
            port2, "/v1/extract", {"video_path": str(late_vid), "game": "lol"}
        )
        assert st_v1 == 200
        assert b_v1["schema_version"] == "1.0"
    finally:
        _stop_server(server2, thread2)


def test_open_rel_nofollow_closes_non_regular_fd_exactly_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item A: _open_rel_nofollow must not double-close target fd when rejecting non-regular files."""
    rec = tmp_path / "rec"
    rec.mkdir()
    fifo = rec / "pipe.mp4"
    os.mkfifo(fifo)

    real_open = os.open
    real_close = os.close
    open_fds: set[int] = set()
    double_closed: list[int] = []
    target_fds: list[int] = []
    target_close_count = 0

    def tracking_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        fd = real_open(path, flags, *args, **kwargs)
        open_fds.add(fd)
        if str(path) == "pipe.mp4":
            target_fds.append(fd)
        return fd

    def tracking_close(fd: int) -> None:
        nonlocal target_close_count
        if target_fds and fd == target_fds[0]:
            target_close_count += 1
        if fd not in open_fds:
            double_closed.append(fd)
        else:
            open_fds.remove(fd)
        real_close(fd)

    monkeypatch.setattr(os, "open", tracking_open)
    monkeypatch.setattr(os, "close", tracking_close)

    with pytest.raises(PathNotAllowedError):
        open_pinned_media(str(fifo), rec)

    assert len(target_fds) == 1
    assert target_close_count == 1
    assert double_closed == []
    assert open_fds == set()


def test_v2_body_read_mid_pause_within_deadline_succeeds_and_timeout_returns_400(
    tmp_path: Path,
) -> None:
    """Item B: 350ms pause inside 1.0s body_read_timeout succeeds; exceeding deadline returns 400."""
    rec = tmp_path / "rec"
    rec.mkdir()
    video = rec / "ok.mp4"
    video.write_bytes(b"placeholder")

    def ok_extract(vpath: Any, **kwargs: Any) -> AnalysisResult:
        return AnalysisResult(
            source="",
            source_type="local",
            duration_sec=1200,
            segments=[GameSegment(index=1, start_sec=100, end_sec=500)],
        )

    server, port, thread = _start_server(
        allowed_dir=rec,
        ocr_backend=_FakeClockOCR({}),
        extract_fn=ok_extract,
        body_read_timeout_sec=1.0,
    )
    try:
        # Positive case: send half body, pause 350ms (> 250ms, < 1.0s), send rest -> 200 ready
        body_bytes = json.dumps({"video_path": str(video), "profile": "lol"}).encode("utf-8")
        split_at = len(body_bytes) // 2
        headers = (
            f"POST /v2/extract HTTP/1.1\r\n"
            f"Host: 127.0.0.1\r\n"
            f"Content-Length: {len(body_bytes)}\r\n"
            f"Content-Type: application/json\r\n\r\n"
        ).encode("ascii")

        with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
            sock.settimeout(3.0)
            sock.sendall(headers + body_bytes[:split_at])
            time.sleep(0.35)
            sock.sendall(body_bytes[split_at:])
            chunks: list[bytes] = []
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                chunks.append(chunk)
        raw_resp = b"".join(chunks)
        assert raw_resp, "Expected HTTP 200 response after 350ms mid-body pause"
        head, _, resp_body = raw_resp.partition(b"\r\n\r\n")
        assert b"200" in head.splitlines()[0]
        parsed = json.loads(resp_body.decode("utf-8"))
        assert parsed["status"] == "ready"

        # Negative case: pause beyond 1.0s absolute deadline -> 400 promptly
        t0 = time.monotonic()
        with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
            sock.settimeout(3.0)
            sock.sendall(headers + body_bytes[:split_at])
            chunks2: list[bytes] = []
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                chunks2.append(chunk)
        elapsed = time.monotonic() - t0
        raw_resp2 = b"".join(chunks2)
        assert 0.8 <= elapsed < 2.2
        assert raw_resp2
        head2, _, resp_body2 = raw_resp2.partition(b"\r\n\r\n")
        assert b"400" in head2.splitlines()[0]
        assert "error" in json.loads(resp_body2.decode("utf-8"))
    finally:
        _stop_server(server, thread)


def test_v2_deep_json_recursion_400_symlink_loop_path_not_allowed_and_no_value_echo(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Item C: 20k nested JSON -> 400; symlink loop -> failed/path_not_allowed; no value echo."""
    rec = tmp_path / "rec_secret_root"
    rec.mkdir()
    loop_a = rec / "loop_a_secret.mp4"
    loop_b = rec / "loop_b_secret.mp4"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)

    caplog.set_level(logging.INFO)
    server, port, thread = _start_server(
        allowed_dir=rec,
        ocr_backend=_FakeClockOCR({}),
    )
    try:
        # 1) 20,000-level nested JSON (< 64 KiB) -> 400 (must not crash with RecursionError)
        deep_json = (b"[" * 20_000) + (b"]" * 20_000)
        st, body = _http_post_raw(port, "/v2/extract", deep_json)
        assert st == 400
        assert "error" in body

        # 2) Symlink loop -> 200 failed/path_not_allowed with zero path leak
        st, body = _http_post_json(
            port, "/v2/extract", {"video_path": str(loop_a), "profile": "lol"}
        )
        assert st == 200
        assert body == {"version": 2, "status": "failed", "reason": "path_not_allowed", "timeline": []}
        assert "loop_a_secret" not in caplog.text
        assert "rec_secret_root" not in caplog.text

        # 3) Rejection errors must NOT echo request keys or values
        st_dup, body_dup = _http_post_raw(
            port,
            "/v2/extract",
            b'{"SECRET_DUP_KEY":"v1","SECRET_DUP_KEY":"v2"}',
        )
        assert st_dup == 400
        assert "SECRET_DUP_KEY" not in json.dumps(body_dup)

        st_nan, body_nan = _http_post_raw(
            port,
            "/v2/extract",
            b'{"video_path":NaN,"profile":"lol"}',
        )
        assert st_nan == 400
        assert "NaN" not in json.dumps(body_nan)

        st_bad, body_bad = _http_post_raw(
            port,
            "/v2/extract",
            b'{"SECRET_BAD_JSON":',
        )
        assert st_bad == 400
        assert "SECRET_BAD_JSON" not in json.dumps(body_bad)
    finally:
        _stop_server(server, thread)


def test_v2_watcher_no_busy_loop_on_extra_bytes_and_preserves_disconnect_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item D: extra trailing bytes after request body must not spin watcher CPU; disconnect still cancels."""
    import select as _select
    from vodmark import server as server_mod

    rec = tmp_path / "rec"
    rec.mkdir()
    video = rec / "v.mp4"
    video.write_bytes(b"placeholder")

    select_calls = 0
    real_select = _select.select

    def counting_select(*args: Any, **kwargs: Any) -> Any:
        nonlocal select_calls
        select_calls += 1
        return real_select(*args, **kwargs)

    monkeypatch.setattr(server_mod.select, "select", counting_select)

    started = threading.Event()
    cancelled = threading.Event()

    def wait_cancel_extract(vpath: Any, **kwargs: Any) -> AnalysisResult:
        cancel_ev: threading.Event = kwargs["cancel_event"]
        started.set()
        if cancel_ev.wait(timeout=3.0):
            cancelled.set()
            raise ExtractionCancelledError("cancelled by disconnect")
        return AnalysisResult(
            source="",
            source_type="local",
            duration_sec=1200,
            segments=[GameSegment(index=1, start_sec=100, end_sec=500)],
        )

    server, port, thread = _start_server(
        allowed_dir=rec,
        ocr_backend=_FakeClockOCR({}),
        extract_fn=wait_cancel_extract,
    )
    try:
        body_bytes = json.dumps({"video_path": str(video), "profile": "lol"}).encode("utf-8")
        req_bytes = (
            f"POST /v2/extract HTTP/1.1\r\n"
            f"Host: 127.0.0.1\r\n"
            f"Content-Length: {len(body_bytes)}\r\n"
            f"Content-Type: application/json\r\n\r\n"
        ).encode("ascii") + body_bytes

        sock = socket.create_connection(("127.0.0.1", port), timeout=3.0)
        try:
            sock.sendall(req_bytes)
            assert started.wait(timeout=2.0)
            # Send extra bytes while extraction is in progress so they sit in the kernel recv buffer
            sock.sendall(b"EXTRA_TRAILING_BYTES")
            time.sleep(0.05)
            before = select_calls
            time.sleep(0.30)
            delta = select_calls - before
            assert delta <= 25, f"Watcher busy-looped: {delta} select() calls in 0.30s"
            assert not cancelled.is_set()
        finally:
            sock.close()

        assert cancelled.wait(timeout=2.0), "Disconnect cancellation must still fire after extra bytes"
    finally:
        _stop_server(server, thread)


def test_connection_limit_503_exact_content_length_and_slot_reclaim(tmp_path: Path) -> None:
    """Item D: 503 Too many connections has exact Content-Length, valid JSON body, and reclaims slots."""
    rec = tmp_path / "rec"
    rec.mkdir()
    video = rec / "v.mp4"
    video.write_bytes(b"placeholder")

    started = threading.Event()
    release = threading.Event()

    def gated_extract(vpath: Any, **kwargs: Any) -> AnalysisResult:
        started.set()
        release.wait(timeout=3.0)
        return AnalysisResult(
            source="",
            source_type="local",
            duration_sec=1200,
            segments=[GameSegment(index=1, start_sec=100, end_sec=500)],
        )

    server, port, thread = _start_server(
        allowed_dir=rec,
        max_concurrency=1,
        max_inflight=1,
        max_connections=1,
        ocr_backend=_FakeClockOCR({}),
        extract_fn=gated_extract,
    )
    try:
        r1: list[tuple[int, dict[str, Any]]] = []
        t1 = threading.Thread(
            target=lambda: r1.append(
                _http_post_json(port, "/v2/extract", {"video_path": str(video), "profile": "lol"})
            )
        )
        t1.start()
        assert started.wait(timeout=2.0)

        # Second connection hits max_connections=1 -> 503 with exact Content-Length and parseable JSON
        st503, hdrs503, raw503 = _http_post_raw_bytes(
            port, "/v2/extract", json.dumps({"video_path": str(video), "profile": "lol"}).encode("utf-8")
        )
        assert st503 == 503
        cl = int(hdrs503.get("Content-Length", hdrs503.get("content-length", "-1")))
        assert cl == len(raw503)
        assert json.loads(raw503.decode("utf-8")) == {"error": "Too many connections"}

        # Release first request and verify connection + concurrency slots are reclaimed
        release.set()
        t1.join(timeout=3.0)
        assert r1 and r1[0][0] == 200 and r1[0][1]["status"] == "ready"

        st_after, body_after = _http_post_json(
            port, "/v2/extract", {"video_path": str(video), "profile": "lol"}
        )
        assert st_after == 200
        assert body_after["status"] == "ready"
    finally:
        release.set()
        _stop_server(server, thread)


def test_v2_wire_response_matches_contract_size_guard_and_stays_under_700kib(
    tmp_path: Path,
) -> None:
    """Item E: v2 HTTP wire bytes use the same UTF-8 JSON encoding as contract size guard and never exceed 700 KiB."""
    from vodmark.contract import _serialized_size

    rec = tmp_path / "rec"
    rec.mkdir()
    video = rec / "v.mp4"
    video.write_bytes(b"placeholder")

    # Build a 128-segment result + a JPEG padded with a valid JPEG COM segment so that
    # compact JSON is just under 700 KiB while spaced json.dumps would exceed 700 KiB.
    segments = [
        GameSegment(index=i + 1, start_sec=i * 20, end_sec=i * 20 + 15, sample_count=3)
        for i in range(MAX_TIMELINE_ITEMS)
    ]
    base_jpeg = _make_clean_hud_jpeg(rows=1, width=320, row_height=80)
    # Build a probe response to measure exact overhead without HUD
    policy = get_profile_policy("lol")
    assert policy is not None
    res_template = AnalysisResult(
        source=str(video),
        source_type="local",
        duration_sec=3600,
        game="lol",
        segments=segments,
        hud_strips_count=1,
        hud_strip_segment_indices=[1],
    )
    base_resp = build_v2_extraction_response(res_template, policy=policy, hud_jpeg_bytes=base_jpeg)
    compact_overhead = _serialized_size(base_resp) - len(base_resp["payload"]["hud_jpeg_base64"])
    # Choose JPEG byte size so base64 + overhead sits ~600 bytes below MAX_V2_RESPONSE_BYTES
    # (128 segments + segment_meta adds > 4000 bytes of spaces under default json.dumps!)
    target_b64_len = MAX_V2_RESPONSE_BYTES - compact_overhead - 600
    target_jpeg_len = min(MAX_HUD_JPEG_BYTES - 64, (target_b64_len // 4) * 3)
    # Insert valid JPEG COM markers (FF FE <len> <payload>) right before EOI (FF D9)
    assert base_jpeg.endswith(b"\xff\xd9")
    pad_needed = target_jpeg_len - len(base_jpeg)
    assert pad_needed > 0
    com_chunks: list[bytes] = []
    rem = pad_needed
    while rem > 0:
        # Each COM segment has 4-byte header (FF FE + 2-byte length including itself)
        chunk_total = min(rem, 60_000)
        if chunk_total < 4:
            break
        payload_len = chunk_total - 4
        seg_len = payload_len + 2
        com_chunks.append(b"\xff\xfe" + seg_len.to_bytes(2, "big") + (b"X" * payload_len))
        rem -= chunk_total
    sized_jpeg = base_jpeg[:-2] + b"".join(com_chunks) + b"\xff\xd9"
    assert len(sized_jpeg) <= MAX_HUD_JPEG_BYTES

    # Verify our test fixture genuinely triggers the compact-vs-spaced discrepancy!
    check_resp = build_v2_extraction_response(res_template, policy=policy, hud_jpeg_bytes=sized_jpeg)
    assert _serialized_size(check_resp) <= MAX_V2_RESPONSE_BYTES
    assert len(json.dumps(check_resp, ensure_ascii=False).encode("utf-8")) > MAX_V2_RESPONSE_BYTES

    def big_extract(vpath: Any, **kwargs: Any) -> AnalysisResult:
        hud_out = kwargs.get("hud_out")
        if hud_out:
            Path(hud_out).write_bytes(sized_jpeg)
        return AnalysisResult(
            source=str(video),
            source_type="local",
            duration_sec=3600,
            game="lol",
            segments=segments,
            hud_image_path=str(hud_out) if hud_out else None,
            hud_strips_count=1,
            hud_strip_segment_indices=[1],
        )

    server, port, thread = _start_server(
        allowed_dir=rec,
        ocr_backend=_FakeClockOCR({}),
        extract_fn=big_extract,
    )
    try:
        st, hdrs, raw_wire = _http_post_raw_bytes(
            port,
            "/v2/extract",
            json.dumps({"video_path": str(video), "profile": "lol"}).encode("utf-8"),
        )
        assert st == 200
        parsed = json.loads(raw_wire.decode("utf-8"))
        assert parsed["status"] == "ready"
        assert len(raw_wire) == _serialized_size(parsed)
        assert len(raw_wire) <= MAX_V2_RESPONSE_BYTES
        cl = int(hdrs.get("Content-Length", hdrs.get("content-length", "-1")))
        assert cl == len(raw_wire)
    finally:
        _stop_server(server, thread)
