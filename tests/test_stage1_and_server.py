from __future__ import annotations

import base64
import io
import json
import logging
import os
import random
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from vodmark import __version__
from vodmark.cli import build_parser, main
from vodmark.ffmpeg import _ACTIVE_PROCS, _ACTIVE_PROCS_LOCK, terminate_active_subprocesses
from vodmark.games.lol import (
    FrameObservation,
    cluster_clock_observations,
    save_compact_hud_jpeg,
    segment_hud_observations,
)
from vodmark.models import (
    SCHEMA_VERSION,
    AnalysisResult,
    ExtractionTimeoutError,
    GameSegment,
    PipelineConfig,
)
from vodmark.ocr import RapidClockOCR
from vodmark.server import VodmarkHTTPServer
from vodmark.sources.bilibili import analyze_bilibili_videoshot
from vodmark.sources.local import analyze_local_video, extract_local_video
from vodmark.vlm import (
    ChampionGuess,
    VLMConfig,
    _extract_json_payload,
    identify_hud_image,
    identify_lol_champions,
    identify_probe_result,
)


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
# 1. Partial HUD extraction failure -> hud_strip_segment_indices & backfill
# ---------------------------------------------------------------------------


def test_partial_hud_extraction_records_indices_and_backfills_correctly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = tmp_path / "two_games.mp4"
    video.write_bytes(b"placeholder")
    out_dir = tmp_path / "out"

    # Two games detected by clock OCR:
    # Game 1 (start=300): coarse frames have clock, but HUD is occluded (in_game=False) everywhere -> HUD extraction fails for game 1.
    # Game 2 (start=1200): coarse frames have both clock and HUD (in_game=True) -> HUD extraction succeeds for game 2.
    clock_by_ts = {
        360: 60,
        420: 120,
        480: 180,
        1260: 60,
        1320: 120,
        1380: 180,
    }

    def fake_extract(
        video_path: str | Path, ts: int, out_path: str | Path, timeout_sec: float = 10.0
    ) -> bool:
        in_game = 1200 <= ts <= 1400
        _make_frame(out_path, ts, in_game=in_game)
        return True

    monkeypatch.setattr("vodmark.sources.local.probe_duration", lambda p, timeout_sec=10.0: 1800)
    monkeypatch.setattr("vodmark.sources.local.extract_frame", fake_extract)

    res = extract_local_video(
        video,
        config=PipelineConfig(coarse_step_sec=60, min_duration_sec=600, max_workers=2),
        out_dir=out_dir,
        ocr_backend=_FakeClockOCR(clock_by_ts),
    )

    assert len(res.segments) == 2
    assert res.hud_strips_count == 1
    assert res.hud_strip_segment_indices == [2]

    # Roundtrip via from_dict (and verify backward compat for old JSON without the field)
    restored = AnalysisResult.from_dict(res.to_dict())
    assert restored.hud_strip_segment_indices == [2]

    legacy_dict = res.to_dict()
    legacy_dict.pop("hud_strip_segment_indices")
    legacy_restored = AnalysisResult.from_dict(legacy_dict)
    assert legacy_restored.hud_strip_segment_indices == []

    # Identify backfill must map VLM index 1 -> segment.index 2 (and ignore out-of-range index 99)
    seen_game_counts: list[int] = []

    def fake_vlm(
        stacked: Image.Image | bytes, game_count: int, cfg: VLMConfig
    ) -> tuple[list[ChampionGuess], dict[str, int]]:
        seen_game_counts.append(game_count)
        return (
            [
                ChampionGuess(index=1, champion_zh="盲僧", champion_en="Lee Sin"),
                ChampionGuess(index=99, champion_zh="越界", champion_en="OutOfRange"),
            ],
            {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        )

    monkeypatch.setattr("vodmark.vlm.identify_lol_champions", fake_vlm)
    vlm_cfg = VLMConfig(base_url="https://example.invalid/v1", api_key="k", model="m")
    filled = identify_probe_result(restored, config=vlm_cfg)

    assert seen_game_counts == [1]
    assert filled.segments[0].champion is None
    assert filled.segments[0].champion_en is None
    assert filled.segments[1].champion == "盲僧"
    assert filled.segments[1].champion_en == "Lee Sin"


# ---------------------------------------------------------------------------
# 2. HUD extraction: reuse coarse frame & offset retry when HUD absent
# ---------------------------------------------------------------------------


def test_hud_extraction_reuses_coarse_frame_without_extra_ffmpeg_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = tmp_path / "reuse.mp4"
    video.write_bytes(b"placeholder")
    hud_out = tmp_path / "hud.jpg"

    clock_by_ts = {360: 60, 420: 120, 480: 180}
    hud_extract_calls: list[int] = []

    def fake_extract(
        video_path: str | Path, ts: int, out_path: str | Path, timeout_sec: float = 10.0
    ) -> bool:
        if Path(out_path).name.startswith("hud_"):
            hud_extract_calls.append(ts)
        _make_frame(out_path, ts, in_game=(300 <= ts <= 500))
        return True

    monkeypatch.setattr("vodmark.sources.local.probe_duration", lambda p, timeout_sec=10.0: 900)
    monkeypatch.setattr("vodmark.sources.local.extract_frame", fake_extract)

    res = analyze_local_video(
        video,
        config=PipelineConfig(
            coarse_step_sec=60,
            min_duration_sec=600,
            max_workers=2,
            save_hud_path=str(hud_out),
        ),
        ocr_backend=_FakeClockOCR(clock_by_ts),
    )
    assert res.hud_strips_count == 1
    assert res.hud_strip_segment_indices == [1]
    assert hud_extract_calls == []


def test_hud_extraction_retries_offsets_when_target_lacks_hud(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = tmp_path / "retry.mp4"
    video.write_bytes(b"placeholder")
    hud_out = tmp_path / "hud.jpg"

    # Clock detected at 360, 420, 480 -> start=300, end refined around 480
    # Target HUD timestamp = max(360, min(450, 600)) = 450.
    # Make coarse frames have hud_in_game=False (simulating shop open during coarse scan),
    # and make target 450 also have hud=False, while offset +30 (480) has hud=True when called as hud_*.jpg!
    clock_by_ts = {360: 60, 420: 120, 480: 180}
    hud_attempts: list[int] = []

    def fake_extract(
        video_path: str | Path, ts: int, out_path: str | Path, timeout_sec: float = 10.0
    ) -> bool:
        name = Path(out_path).name
        if name.startswith("hud_"):
            hud_attempts.append(ts)
            # First attempt (target) has no HUD; second attempt (+30) has valid HUD
            _make_frame(out_path, ts, in_game=(len(hud_attempts) >= 2))
        else:
            _make_frame(out_path, ts, in_game=False)
        return True

    monkeypatch.setattr("vodmark.sources.local.probe_duration", lambda p, timeout_sec=10.0: 900)
    monkeypatch.setattr("vodmark.sources.local.extract_frame", fake_extract)

    res = analyze_local_video(
        video,
        config=PipelineConfig(
            coarse_step_sec=60,
            min_duration_sec=600,
            max_workers=2,
            save_hud_path=str(hud_out),
        ),
        ocr_backend=_FakeClockOCR(clock_by_ts),
    )
    assert len(hud_attempts) == 2
    assert res.hud_strips_count == 1
    assert res.hud_strip_segment_indices == [1]


# ---------------------------------------------------------------------------
# 3. Global timeout budget & consecutive failure circuit breaker
# ---------------------------------------------------------------------------


def test_global_timeout_budget_raises_extraction_timeout_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = tmp_path / "slow.mp4"
    video.write_bytes(b"placeholder")

    def slow_extract(
        video_path: str | Path, ts: int, out_path: str | Path, timeout_sec: float = 10.0
    ) -> bool:
        time.sleep(0.08)
        return False

    monkeypatch.setattr("vodmark.sources.local.probe_duration", lambda p, timeout_sec=10.0: 1800)
    monkeypatch.setattr("vodmark.sources.local.extract_frame", slow_extract)

    with pytest.raises(ExtractionTimeoutError):
        analyze_local_video(
            video,
            config=PipelineConfig(
                coarse_step_sec=60,
                min_duration_sec=600,
                max_workers=1,
                total_timeout_sec=0.1,
            ),
            ocr_backend=_FakeClockOCR({}),
        )


def test_coarse_scan_consecutive_failure_circuit_breaker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = tmp_path / "broken.mp4"
    video.write_bytes(b"placeholder")

    attempts = 0

    def always_fail(
        video_path: str | Path, ts: int, out_path: str | Path, timeout_sec: float = 10.0
    ) -> bool:
        nonlocal attempts
        attempts += 1
        return False

    monkeypatch.setattr("vodmark.sources.local.probe_duration", lambda p, timeout_sec=10.0: 3600)
    monkeypatch.setattr("vodmark.sources.local.extract_frame", always_fail)

    res = analyze_local_video(
        video,
        config=PipelineConfig(
            coarse_step_sec=60,  # 60 total frames if not broken
            min_duration_sec=600,
            max_workers=1,
            total_timeout_sec=45.0,
        ),
        ocr_backend=_FakeClockOCR({}),
    )
    assert res.segments == []
    assert attempts == 5
    assert res.partial_reasons == ["coarse_frame_failed", "coarse_circuit_breaker"]
    assert res.attempted_samples == 5 and res.successful_samples == 0


# ---------------------------------------------------------------------------
# 4. continues_from_prev_part detection
# ---------------------------------------------------------------------------


def test_continues_from_prev_part_detection() -> None:
    # Case A: clock inferred start < 0 (game started 240s before this part)
    obs_neg = [
        FrameObservation(ts=60, clock_sec=300, hud_in_game=True),
        FrameObservation(ts=120, clock_sec=360, hud_in_game=True),
    ]
    segs_neg = cluster_clock_observations(obs_neg, video_duration_sec=1800)
    assert len(segs_neg) == 1
    assert segs_neg[0].start_sec == 0
    assert segs_neg[0].continues_from_prev_part is True

    # Case B: first frame ts=0 is already in game with raw_median <= 15
    obs_zero = [
        FrameObservation(ts=0, clock_sec=0, hud_in_game=True),
        FrameObservation(ts=60, clock_sec=55, hud_in_game=True),
    ]
    segs_zero = cluster_clock_observations(obs_zero, video_duration_sec=1800)
    assert len(segs_zero) == 1
    assert segs_zero[0].continues_from_prev_part is True

    # Case C: normal match starting mid-video
    obs_normal = [
        FrameObservation(ts=360, clock_sec=60, hud_in_game=True),
        FrameObservation(ts=420, clock_sec=120, hud_in_game=True),
    ]
    segs_normal = cluster_clock_observations(obs_normal, video_duration_sec=1800)
    assert len(segs_normal) == 1
    assert segs_normal[0].continues_from_prev_part is False

    # Case D: HUD heuristic starting at ts=0
    hud_obs = [FrameObservation(ts=t, hud_in_game=True) for t in range(0, 300, 60)]
    hud_segs = segment_hud_observations(hud_obs, video_duration_sec=1800)
    assert len(hud_segs) == 1
    assert hud_segs[0].continues_from_prev_part is True

    # Backward compat: GameSegment.from_dict without continues_from_prev_part
    seg_legacy = GameSegment.from_dict({"index": 1, "start_sec": 100, "end_sec": 500})
    assert seg_legacy.continues_from_prev_part is False


# ---------------------------------------------------------------------------
# 5. Sidecar HTTP server tests (/health, /v1/extract, errors, concurrency)
# ---------------------------------------------------------------------------


def _http_request(
    base_url: str,
    method: str,
    path: str,
    body: dict[str, Any] | bytes | None = None,
) -> tuple[int, dict[str, Any]]:
    data: bytes | None = None
    headers: dict[str, str] = {}
    if isinstance(body, dict):
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif isinstance(body, bytes):
        data = body
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_sidecar_http_server_endpoints_and_concurrency(tmp_path: Path, caplog) -> None:
    caplog.set_level(logging.INFO, logger="vodmark.extraction")
    video_ok = tmp_path / "part_001.flv"
    video_ok.write_bytes(b"video-data")
    video_short = tmp_path / "short.flv"
    video_short.write_bytes(b"short-data")
    video_timeout = tmp_path / "timeout.flv"
    video_timeout.write_bytes(b"timeout-data")
    video_slow = tmp_path / "slow.flv"
    video_slow.write_bytes(b"slow-data")

    slow_entered = threading.Event()
    slow_release = threading.Event()

    def fake_extract_fn(
        video_path: Path,
        *,
        config: PipelineConfig,
        hud_out: Path | None = None,
        ocr_backend: Any = None,
    ) -> AnalysisResult:
        name = Path(video_path).name
        if name == "short.flv":
            return AnalysisResult(
                source=str(video_path),
                source_type="local",
                duration_sec=180,
                game=config.game,
                skipped=True,
                skip_reason="duration_below_threshold (180s < 600s)",
            )
        if name == "timeout.flv":
            raise ExtractionTimeoutError("Extraction timed out during coarse scan.")
        if name == "slow.flv":
            slow_entered.set()
            slow_release.wait(timeout=3.0)
            return AnalysisResult(
                source=str(video_path),
                source_type="local",
                duration_sec=1200,
                game=config.game,
            )

        assert hud_out is not None
        img = Image.new("RGB", (200, 60), (15, 180, 40))
        img.save(hud_out, format="JPEG", quality=80)
        return AnalysisResult(
            source=str(video_path),
            source_type="local",
            duration_sec=3600,
            game=config.game,
            hud_image_path=str(hud_out),
            hud_strips_count=1,
            hud_strip_segment_indices=[1],
            segments=[
                GameSegment(
                    index=1,
                    start_sec=356,
                    end_sec=1284,
                    confidence=1.0,
                    detection_method="clock_ocr",
                    continues_from_prev_part=False,
                    continues_to_next_part=False,
                    sample_count=15,
                )
            ],
        )

    server = VodmarkHTTPServer(
        ("127.0.0.1", 0),
        workers=2,
        max_concurrency=1,
        ocr_backend=_FakeClockOCR({}),
        extract_fn=fake_extract_fn,
    )
    host, port = server.server_address
    base_url = f"http://{host}:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # 1) GET /health
        status, data = _http_request(base_url, "GET", "/health")
        assert status == 200
        assert data == {"status": "ok", "version": __version__}

        # 2) Unknown path -> 404
        status, data = _http_request(base_url, "GET", "/unknown")
        assert status == 404
        assert "error" in data

        # 3) Normal POST /v1/extract -> 200 with pure base64 JPEG
        status, data = _http_request(
            base_url,
            "POST",
            "/v1/extract",
            {"video_path": str(video_ok), "game": "lol", "timeout_sec": 30},
        )
        assert status == 200
        assert data["schema_version"] == SCHEMA_VERSION
        assert data["game"] == "lol"
        assert data["duration_sec"] == 3600
        assert data["partial"] is False
        assert data["adaptive"] is False and data["partial_reasons"] == []
        assert data["stage_timings"] == {}
        summary = next(r.message for r in caplog.records if r.message.startswith("extract_summary "))
        assert json.loads(summary.split(" ", 1)[1])["hud_strips"] == 1
        assert str(video_ok) not in summary and "hud_jpeg_base64" not in summary
        assert data["elapsed_sec"] >= 0
        assert data["skipped"] is False
        assert data["hud_strip_segment_indices"] == [1]
        assert isinstance(data["hud_jpeg_base64"], str)
        assert not data["hud_jpeg_base64"].startswith("data:")
        decoded = base64.b64decode(data["hud_jpeg_base64"])
        assert decoded.startswith(b"\xff\xd8\xff")
        assert data["segments"][0]["continues_from_prev_part"] is False
        assert set(data["segments"][0].keys()) == {
            "index",
            "start_sec",
            "end_sec",
            "confidence",
            "detection_method",
            "continues_from_prev_part",
            "continues_to_next_part",
            "sample_count",
        }
        assert "champion" not in data["segments"][0]
        assert "champion_en" not in data["segments"][0]

        # 4) Short clip skipped -> 200 with hud_jpeg_base64 = None
        status, data = _http_request(
            base_url,
            "POST",
            "/v1/extract",
            {"video_path": str(video_short)},
        )
        assert status == 200
        assert data["skipped"] is True
        assert data["hud_jpeg_base64"] is None
        assert data["hud_strip_segment_indices"] == []

        # 5) Invalid params -> 400
        for bad_body in (
            b"not-json",
            {},
            {"video_path": str(video_ok), "game": "dota2"},
            {"video_path": str(video_ok), "timeout_sec": 0},
            {"video_path": str(video_ok), "coarse_step_sec": -10},
            {"video_path": str(video_ok), "min_duration_sec": -1},
            {"video_path": str(video_ok), "max_hud_bytes": 0},
            {"video_path": str(video_ok), "timeout_sec": True},
        ):
            status, data = _http_request(base_url, "POST", "/v1/extract", bad_body)
            assert status == 400, f"Expected 400 for {bad_body!r}, got {status}: {data}"
            assert "error" in data

        # 6) Missing file -> 404
        status, data = _http_request(
            base_url,
            "POST",
            "/v1/extract",
            {"video_path": str(tmp_path / "does_not_exist.flv")},
        )
        assert status == 404
        assert "error" in data

        # 7) Internal timeout -> 504
        status, data = _http_request(
            base_url,
            "POST",
            "/v1/extract",
            {"video_path": str(video_timeout), "timeout_sec": 5},
        )
        assert status == 504
        assert "error" in data

        # 8) Concurrency limit (max_concurrency=1): 2nd request times out waiting for slot -> 504
        holder_result: list[tuple[int, dict[str, Any]]] = []

        def _hold() -> None:
            holder_result.append(
                _http_request(
                    base_url,
                    "POST",
                    "/v1/extract",
                    {"video_path": str(video_slow), "timeout_sec": 5},
                )
            )

        t_hold = threading.Thread(target=_hold)
        t_hold.start()
        assert slow_entered.wait(timeout=2.0)

        status2, data2 = _http_request(
            base_url,
            "POST",
            "/v1/extract",
            {"video_path": str(video_ok), "timeout_sec": 0.15},
        )
        assert status2 == 504
        assert "slot" in data2["error"].lower()

        slow_release.set()
        t_hold.join(timeout=3.0)
        assert holder_result[0][0] == 200
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 6. vlm.py raw JPEG passthrough, non-greedy JSON parsing, error branches
# ---------------------------------------------------------------------------


def test_vlm_identify_hud_image_sends_raw_jpeg_bytes_without_reencoding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hud_path = tmp_path / "hud.jpg"
    img = Image.new("RGB", (300, 90), (40, 120, 200))
    img.save(hud_path, format="JPEG", quality=63)
    original_bytes = hud_path.read_bytes()
    assert original_bytes.startswith(b"\xff\xd8\xff")

    captured_urls: list[str] = []

    class _FakeResp:
        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *a: Any) -> None:
            pass

        def read(self) -> bytes:
            return json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": '{"games":[{"index":1,"champion_zh":"岩雀","champion_en":"Taliyah"}]}'
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }
            ).encode("utf-8")

    def fake_urlopen(req: urllib.request.Request, timeout: float = 0) -> _FakeResp:
        body = json.loads(req.data.decode("utf-8"))  # type: ignore[union-attr]
        image_url = body["messages"][0]["content"][1]["image_url"]["url"]
        captured_urls.append(image_url)
        return _FakeResp()

    monkeypatch.setattr("vodmark.vlm.urllib.request.urlopen", fake_urlopen)
    cfg = VLMConfig(base_url="https://example.invalid/v1", api_key="k", model="m")
    guesses, tokens = identify_hud_image(hud_path, 1, cfg)

    assert len(guesses) == 1
    assert guesses[0].champion_zh == "岩雀"
    assert tokens["total_tokens"] == 15
    prefix = "data:image/jpeg;base64,"
    assert captured_urls[0].startswith(prefix)
    sent_bytes = base64.b64decode(captured_urls[0][len(prefix) :])
    assert sent_bytes == original_bytes


def test_vlm_extract_json_payload_non_greedy_and_error() -> None:
    # Multiple JSON objects in response text: greedy regex would fail to parse
    text = (
        'Note: {"meta": "ignored"} followed by '
        '{"games": [{"index": 1, "champion_zh": "阿狸", "champion_en": "Ahri"}]} '
        'and trailing {"other": true}'
    )
    parsed = _extract_json_payload(text)
    assert parsed["games"][0]["champion_en"] == "Ahri"

    with pytest.raises(RuntimeError, match="Failed to parse JSON"):
        _extract_json_payload("no json object here at all")


@pytest.mark.parametrize(
    ("side_effect", "match"),
    [
        (urllib.error.URLError("connection refused"), "VLM request failed"),
        (TimeoutError("read timed out"), "VLM request failed"),
        (b"not-valid-json", "invalid JSON"),
        (b'{"choices": []}', "choices"),
        (b'{"choices": [{"message": {}}]}', "message.content"),
    ],
)
def test_vlm_identify_lol_champions_error_branches(
    monkeypatch: pytest.MonkeyPatch,
    side_effect: Exception | bytes,
    match: str,
) -> None:
    class _BytesResp:
        def __init__(self, raw: bytes) -> None:
            self._raw = raw

        def __enter__(self) -> "_BytesResp":
            return self

        def __exit__(self, *a: Any) -> None:
            pass

        def read(self) -> bytes:
            return self._raw

    def fake_urlopen(req: Any, timeout: float = 0) -> Any:
        if isinstance(side_effect, Exception):
            raise side_effect
        return _BytesResp(side_effect)

    monkeypatch.setattr("vodmark.vlm.urllib.request.urlopen", fake_urlopen)
    cfg = VLMConfig(base_url="https://example.invalid/v1", api_key="k", model="m")
    with pytest.raises(RuntimeError, match=match):
        identify_lol_champions(b"\xff\xd8\xffdummy", 1, cfg)


# ---------------------------------------------------------------------------
# 7. save_compact_hud_jpeg warning when exceeding max_bytes
# ---------------------------------------------------------------------------


def test_save_compact_hud_jpeg_logs_warning_when_over_budget(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    rng = random.Random(7)
    img = Image.new("RGB", (600, 400))
    img.putdata(
        [(rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255)) for _ in range(600 * 400)]
    )
    out = tmp_path / "tiny_budget.jpg"
    with caplog.at_level(logging.WARNING, logger="vodmark.games.lol"):
        size = save_compact_hud_jpeg(img, out, max_bytes=500, min_width=480)
    assert size > 500
    assert out.is_file()
    assert any("exceeded max_bytes budget" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# 8. bilibili.py grid dimension validation & empty videoshot handling
# ---------------------------------------------------------------------------


def test_bilibili_videoshot_guards_invalid_grid_and_empty_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_view_and_bad_shot(url: str, timeout_sec: float = 15.0) -> dict[str, Any]:
        if "web-interface/view" in url:
            return {"pages": [{"page": 1, "cid": 123, "duration": 1200}]}
        return {
            "img_x_len": 0,
            "img_y_len": 10,
            "img_x_size": 160,
            "img_y_size": 90,
            "image": ["//example.invalid/1.jpg"],
            "index": [0, 6],
        }

    monkeypatch.setattr("vodmark.sources.bilibili._fetch_json", fake_view_and_bad_shot)
    with pytest.raises(RuntimeError, match="Invalid Bilibili videoshot grid"):
        analyze_bilibili_videoshot("BV1RaUFzcEsW", part=1)

    def fake_view_and_empty_shot(url: str, timeout_sec: float = 15.0) -> dict[str, Any]:
        if "web-interface/view" in url:
            return {"pages": [{"page": 1, "cid": 123, "duration": 1200}]}
        return {
            "img_x_len": 10,
            "img_y_len": 10,
            "img_x_size": 160,
            "img_y_size": 90,
            "image": [],
            "index": [],
        }

    monkeypatch.setattr("vodmark.sources.bilibili._fetch_json", fake_view_and_empty_shot)
    res = analyze_bilibili_videoshot("BV1RaUFzcEsW", part=1)
    assert res.segments == []


# ---------------------------------------------------------------------------
# 9. CLI new args (--game, --workers, --timeout, serve) & unified exit codes
# ---------------------------------------------------------------------------


def test_cli_new_options_and_error_exit_codes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = build_parser()
    ex_args = parser.parse_args(
        ["extract", "demo.mp4", "--game", "lol", "--workers", "3", "--timeout", "30"]
    )
    assert ex_args.game == "lol"
    assert ex_args.workers == 3
    assert ex_args.timeout == 30.0

    serve_args = parser.parse_args(
        ["serve", "--host", "127.0.0.1", "--port", "9090", "--workers", "2", "--max-concurrency", "4"]
    )
    assert serve_args.command == "serve"
    assert serve_args.host == "127.0.0.1"
    assert serve_args.port == 9090
    assert serve_args.workers == 2
    assert serve_args.max_concurrency == 4

    # Unsupported game -> exit code 1
    rc_bad_game = main(["extract", "demo.mp4", "--game", "valorant"])
    assert rc_bad_game == 1
    assert "Unsupported game" in capsys.readouterr().err

    # Timeout -> exit code 124
    def raise_timeout(*a: Any, **kw: Any) -> Any:
        raise ExtractionTimeoutError("timed out after 10s")

    monkeypatch.setattr("vodmark.cli.extract_local_video", raise_timeout)
    rc_timeout = main(["extract", "demo.mp4", "--timeout", "10"])
    assert rc_timeout == 124
    assert "timed out" in capsys.readouterr().err

    # KeyboardInterrupt -> exit code 130
    def raise_kb(*a: Any, **kw: Any) -> Any:
        raise KeyboardInterrupt()

    monkeypatch.setattr("vodmark.cli.extract_local_video", raise_kb)
    assert main(["extract", "demo.mp4"]) == 130


# ---------------------------------------------------------------------------
# 10. Phase 1 review rework regression tests
# ---------------------------------------------------------------------------


def test_slow_ocr_exceeds_timeout_and_rapid_ocr_lock_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = tmp_path / "slow_ocr.mp4"
    video.write_bytes(b"placeholder")

    class _SlowClockOCR:
        def read_clock(self, crop: Image.Image) -> tuple[int, str] | None:
            time.sleep(0.12)
            return 60, "01:00"

    def fast_extract(
        video_path: str | Path, ts: int, out_path: str | Path, timeout_sec: float = 10.0
    ) -> bool:
        _make_frame(out_path, ts, in_game=True)
        return True

    monkeypatch.setattr("vodmark.sources.local.probe_duration", lambda p, timeout_sec=10.0: 900)
    monkeypatch.setattr("vodmark.sources.local.extract_frame", fast_extract)

    with pytest.raises(ExtractionTimeoutError):
        analyze_local_video(
            video,
            config=PipelineConfig(
                coarse_step_sec=300,
                min_duration_sec=600,
                max_workers=1,
                total_timeout_sec=0.08,
            ),
            ocr_backend=_SlowClockOCR(),
        )

    # RapidClockOCR lock contention timeout
    ocr = object.__new__(RapidClockOCR)
    ocr._lock = threading.Lock()
    ocr._engine = lambda arr: ([], None)
    ocr._lock.acquire()
    try:
        with pytest.raises(ExtractionTimeoutError, match="OCR engine lock"):
            ocr.read_clock(Image.new("RGB", (40, 20)), timeout_sec=0.02)
    finally:
        ocr._lock.release()


def test_server_post_extract_timeout_check_and_shutdown_503_and_allowed_dir(
    tmp_path: Path,
) -> None:
    allowed_dir = tmp_path / "rec"
    allowed_dir.mkdir()
    video_in = allowed_dir / "inside.flv"
    video_in.write_bytes(b"inside")
    video_out = tmp_path / "outside.flv"
    video_out.write_bytes(b"outside")

    def slow_return_extract_fn(
        video_path: Path,
        *,
        config: PipelineConfig,
        hud_out: Path | None = None,
        ocr_backend: Any = None,
    ) -> AnalysisResult:
        if config.total_timeout_sec < 0.2:
            time.sleep(0.12)
        return AnalysisResult(
            source=str(video_path),
            source_type="local",
            duration_sec=1200,
            game=config.game,
        )

    server = VodmarkHTTPServer(
        ("127.0.0.1", 0),
        workers=1,
        max_concurrency=1,
        allowed_dir=allowed_dir,
        ocr_backend=_FakeClockOCR({}),
        extract_fn=slow_return_extract_fn,
    )
    host, port = server.server_address
    base_url = f"http://{host}:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # Inside allowed_dir -> 200
        status, data = _http_request(
            base_url, "POST", "/v1/extract", {"video_path": str(video_in), "timeout_sec": 5}
        )
        assert status == 200
        assert data["duration_sec"] == 1200

        # Outside allowed_dir -> 400
        status, data = _http_request(
            base_url, "POST", "/v1/extract", {"video_path": str(video_out), "timeout_sec": 5}
        )
        assert status == 400
        assert "allowed_dir" in data["error"]

        # NaN / Inf timeout_sec and NUL byte in video_path -> 400
        for bad_raw in (
            json.dumps({"video_path": str(video_in)}).replace("}", ', "timeout_sec": NaN}').encode(),
            json.dumps({"video_path": str(video_in)}).replace("}", ', "timeout_sec": Infinity}').encode(),
            {"video_path": f"{allowed_dir}/bad\x00name.flv"},
        ):
            st, err = _http_request(base_url, "POST", "/v1/extract", bad_raw)
            assert st == 400, f"Expected 400 for {bad_raw!r}, got {st}: {err}"

        # Post-extract timeout check returns 504 even when extract_fn returns normally
        status, data = _http_request(
            base_url, "POST", "/v1/extract", {"video_path": str(video_in), "timeout_sec": 0.05}
        )
        assert status == 504
        assert "timed out" in data["error"].lower()

        # Shutting down -> 503
        server.begin_shutdown()
        status, data = _http_request(
            base_url, "POST", "/v1/extract", {"video_path": str(video_in), "timeout_sec": 5}
        )
        assert status == 503
        assert "shutting down" in data["error"].lower()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups required")
def test_terminate_active_subprocesses_kills_process_group_and_grandchildren() -> None:
    script = (
        "import subprocess, sys, time; "
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        "print(child.pid, flush=True); "
        "time.sleep(30)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        start_new_session=True,
    )
    with _ACTIVE_PROCS_LOCK:
        _ACTIVE_PROCS.add(proc)
    grandchild_pid: int | None = None
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline().strip()
        grandchild_pid = int(line)

        terminated = terminate_active_subprocesses()
        assert terminated >= 1
        proc.wait(timeout=3.0)

        # Wait briefly for OS to reap grandchild
        deadline = time.monotonic() + 2.0
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(grandchild_pid, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.05)
        assert not alive, f"Grandchild PID {grandchild_pid} still alive after terminate_active_subprocesses()"
    finally:
        with _ACTIVE_PROCS_LOCK:
            _ACTIVE_PROCS.discard(proc)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)
        if grandchild_pid is not None:
            try:
                os.kill(grandchild_pid, 9)
            except ProcessLookupError:
                pass


def test_serve_cli_default_host_is_loopback_and_allowed_dir_option() -> None:
    parser = build_parser()
    defaults = parser.parse_args(["serve"])
    assert defaults.host == "127.0.0.1"
    assert defaults.allowed_dir is None

    with_dir = parser.parse_args(["serve", "--allowed-dir", "/rec"])
    assert with_dir.allowed_dir == "/rec"


def test_bilibili_videoshot_respects_total_timeout_sec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def slow_fetch_json(url: str, timeout_sec: float = 15.0) -> dict[str, Any]:
        time.sleep(0.08)
        if "web-interface/view" in url:
            return {"pages": [{"page": 1, "cid": 123, "duration": 1200}]}
        return {
            "img_x_len": 1,
            "img_y_len": 1,
            "img_x_size": 160,
            "img_y_size": 90,
            "image": ["//example.invalid/1.jpg"],
            "index": [0],
        }

    monkeypatch.setattr("vodmark.sources.bilibili._fetch_json", slow_fetch_json)
    with pytest.raises(ExtractionTimeoutError):
        analyze_bilibili_videoshot(
            "BV1RaUFzcEsW",
            part=1,
            config=PipelineConfig(total_timeout_sec=0.05),
        )


def test_pipeline_config_bounds_validation_and_cli_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    video = tmp_path / "v.mp4"
    video.write_bytes(b"placeholder")

    for bad_cfg in (
        PipelineConfig(max_workers=0),
        PipelineConfig(coarse_step_sec=0),
        PipelineConfig(frame_timeout_sec=0.0),
        PipelineConfig(total_timeout_sec=float("nan")),
        PipelineConfig(total_timeout_sec=float("inf")),
        PipelineConfig(min_duration_sec=-1),
        PipelineConfig(max_hud_bytes=0),
    ):
        with pytest.raises(ValueError):
            analyze_local_video(video, config=bad_cfg, ocr_backend=_FakeClockOCR({}))

    for bad_argv in (
        ["extract", str(video), "--workers", "0"],
        ["extract", str(video), "--step", "0"],
        ["extract", str(video), "--frame-timeout", "0"],
        ["extract", str(video), "--timeout", "nan"],
        ["extract", str(video), "--timeout", "inf"],
        ["extract", str(video), "--max-hud-bytes", "0"],
        ["extract", str(video), "--min-duration", "-1"],
        ["analyze", str(video), "--workers", "0"],
        ["analyze", str(video), "--step", "0"],
        ["analyze", str(video), "--timeout", "nan"],
    ):
        assert main(bad_argv) == 1
        assert "error:" in capsys.readouterr().err


def test_identify_probe_skips_vlm_when_segments_exist_but_no_hud(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for key in (
        "VODMARK_VLM_BASE_URL",
        "VODMARK_VLM_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "T630_KEYGW_OPENROUTER_V1_BASE_URL",
        "T630_KEYGW_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setattr(
        "vodmark.vlm.identify_lol_champions",
        lambda *a, **kw: pytest.fail("VLM must not be called when hud_strips_count == 0 and no HUD path"),
    )

    probe = AnalysisResult(
        source="/data/occluded_hud.mp4",
        source_type="local",
        duration_sec=1800,
        skipped=False,
        hud_image_path=None,
        hud_strips_count=0,
        hud_strip_segment_indices=[],
        segments=[GameSegment(index=1, start_sec=300, end_sec=1200)],
    )
    probe_path = tmp_path / "segments.json"
    probe_path.write_text(json.dumps(probe.to_dict()), encoding="utf-8")

    # Direct Python API
    res = identify_probe_result(
        AnalysisResult.from_dict(probe.to_dict()),
        config=VLMConfig(base_url="https://example.invalid/v1", api_key="k", model="m"),
    )
    assert len(res.segments) == 1
    assert res.vlm_tokens is None

    # CLI without VLM credentials -> exit code 0, preserves segments, 0 tokens
    rc = main(["identify", "--probe", str(probe_path)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["segments"]) == 1
    assert out["segments"][0]["start_sec"] == 300
    assert out["segments"][0]["end_sec"] == 1200
    assert out["vlm_tokens"] is None


def test_shutdown_cancels_queued_coarse_scan_frames_without_spawning_more(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Regression: SIGTERM / begin_shutdown during coarse scan kills active frame and spawns no further frames."""
    from vodmark.ffmpeg import terminate_active_subprocesses
    from vodmark.models import ExtractionCancelledError

    video = tmp_path / "coarse_cancel.mp4"
    video.write_bytes(b"placeholder")

    cancel_event = threading.Event()
    spawn_count = 0
    first_started = threading.Event()

    def fake_extract(
        video_path: str | Path,
        ts: int,
        out_path: str | Path,
        timeout_sec: float = 10.0,
        *,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        nonlocal spawn_count
        spawn_count += 1
        first_started.set()
        # Wait until cancelled (simulating active ffmpeg killed by shutdown)
        if cancel_event is not None:
            cancel_event.wait(timeout=2.0)
        return False

    monkeypatch.setattr(
        "vodmark.sources.local.probe_duration",
        lambda p, timeout_sec=10.0, cancel_event=None: 1800,
    )
    monkeypatch.setattr("vodmark.sources.local.extract_frame", fake_extract)

    def _trigger_cancel() -> None:
        assert first_started.wait(timeout=2.0)
        cancel_event.set()
        terminate_active_subprocesses()

    t = threading.Thread(target=_trigger_cancel, daemon=True)
    t.start()

    with pytest.raises(ExtractionCancelledError):
        analyze_local_video(
            video,
            config=PipelineConfig(
                coarse_step_sec=600,  # 3 coarse frames queued
                min_duration_sec=600,
                max_workers=1,
                total_timeout_sec=30.0,
            ),
            ocr_backend=_FakeClockOCR({}),
            cancel_event=cancel_event,
        )

    t.join(timeout=2.0)
    assert spawn_count == 1, f"Expected only 1 frame spawn before cancellation, got {spawn_count}"


def test_ffmpeg_extract_frame_skips_spawn_when_cancel_event_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from vodmark.ffmpeg import extract_frame, probe_duration
    from vodmark.models import ExtractionCancelledError

    cancel_event = threading.Event()
    cancel_event.set()

    def fail_if_called(*a: Any, **kw: Any) -> Any:
        pytest.fail("Popen must not be called when cancel_event is already set")

    monkeypatch.setattr("vodmark.ffmpeg.subprocess.Popen", fail_if_called)

    assert (
        extract_frame(
            tmp_path / "v.mp4",
            0,
            tmp_path / "out.jpg",
            timeout_sec=5.0,
            cancel_event=cancel_event,
        )
        is False
    )
    with pytest.raises(ExtractionCancelledError):
        probe_duration(tmp_path / "v.mp4", timeout_sec=5.0, cancel_event=cancel_event)


def test_compute_hud_target_ts_prefers_midgame_post_lv6() -> None:
    from vodmark.sources.local import _compute_hud_target_ts

    # 15.5m match: picks >= 8min into match (lv6+ so R icon is unlocked)
    seg_15m = GameSegment(index=1, start_sec=56, end_sec=984)
    assert _compute_hud_target_ts(seg_15m, duration=1020) == 536

    # 33m match: picks midpoint (~16.5m in)
    seg_33m = GameSegment(index=2, start_sec=1619, end_sec=3598)
    assert _compute_hud_target_ts(seg_33m, duration=3600) == 2608

    # 10m match: stays 60s before end while >= 8min
    seg_10m = GameSegment(index=3, start_sec=0, end_sec=600)
    assert _compute_hud_target_ts(seg_10m, duration=600) == 480

    # 5m short match: clamps to hi - 60s (hi = min(duration - 1, end_sec) = 299)
    seg_5m = GameSegment(index=4, start_sec=0, end_sec=300)
    assert _compute_hud_target_ts(seg_5m, duration=300) == 239

    # Very short boundary segment: midpoint
    seg_short = GameSegment(index=5, start_sec=100, end_sec=160)
    assert _compute_hud_target_ts(seg_short, duration=200) == 130


def test_budgeted_scan_spreads_samples_and_keeps_hud(tmp_path, monkeypatch):
    from vodmark.sources import local

    video = tmp_path / "slow.mp4"
    video.touch()
    now = 0.0
    samples = []

    def grab(path, ts, out, timeout_sec):
        nonlocal now
        if out.name.startswith("bin_"):
            now += timeout_sec
            return False
        samples.append(ts)
        now += min(2, timeout_sec)
        if timeout_sec < 2:
            return False
        _make_frame(out, ts, in_game=True)
        return True

    monkeypatch.setattr(local, "probe_duration", lambda *a, **kw: 3599)
    monkeypatch.setattr(local, "extract_frame", grab)
    monkeypatch.setattr(local, "time", type("Clock", (), {"monotonic": lambda: now}))
    result = extract_local_video(
        video, PipelineConfig(coarse_step_sec=120, max_workers=1, total_timeout_sec=40),
        out_dir=tmp_path, ocr_backend=_FakeClockOCR({i: i for i in range(3600)}),
    )
    assert result.adaptive and result.partial_reasons == ["refinement_timeout"]
    assert result.partial and now < 40
    assert 2 <= len(samples) < 30 and max(samples) >= 3300
    assert result.segments[0].sample_count == len(samples)
    assert result.hud_strips_count == 1
    assert AnalysisResult.from_dict(result.to_dict()).partial


def test_cgroup_worker_limit(tmp_path, monkeypatch):
    from vodmark.sources.local import _worker_limit

    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(4)), raising=False)
    cpu = tmp_path / "cpu"
    cpu.mkdir()
    (cpu / "cpu.cfs_quota_us").write_text("50000")
    (cpu / "cpu.cfs_period_us").write_text("100000")
    assert _worker_limit(2, tmp_path) == 1
    (tmp_path / "cpu.max").write_text("100000 100000")
    assert _worker_limit(2, tmp_path) == 1
    (tmp_path / "cpu.max").write_text("max 100000")
    assert _worker_limit(8, tmp_path) == 4


def test_soft_stop_during_coarse_scan_keeps_completed_observations(tmp_path, monkeypatch):
    from vodmark.sources import local

    video = tmp_path / "stall.mp4"
    video.touch()
    now = 0.0

    def grab(path, ts, out, timeout_sec):
        nonlocal now
        if ts in (0, 840):
            _make_frame(out, ts, in_game=True)
            return True
        now += timeout_sec
        return False

    monkeypatch.setattr(local, "probe_duration", lambda *a, **kw: 900)
    monkeypatch.setattr(local, "extract_frame", grab)
    monkeypatch.setattr(local, "time", type("Clock", (), {"monotonic": lambda: now}))
    result = extract_local_video(
        video, PipelineConfig(max_workers=1, total_timeout_sec=10),
        out_dir=tmp_path, ocr_backend=_FakeClockOCR({0: 0, 840: 840}),
    )
    assert result.partial_reasons == ["coarse_scan_timeout", "refinement_timeout"]
    assert result.partial and 8 <= now < 10
    assert result.segments[0].sample_count == 2
    assert result.hud_strip_segment_indices == [1]
    assert (tmp_path / "hud.jpg").is_file()


@pytest.fixture
def sparse_flv_video(tmp_path, monkeypatch):
    import shutil
    from vodmark.sources import flv

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg unavailable")
    encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], timeout=5)
    if b"libx264 " not in encoders:
        pytest.skip("libx264 unavailable")
    video = tmp_path / "sample.flv"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=5",
         "-t", "30", "-c:v", "libx264", "-preset", "ultrafast", "-g", "10",
         "-flvflags", "no_duration_filesize", str(video)],
        check=True, timeout=10,
    )
    monkeypatch.setattr(flv, "_MIN_SIZE", 1)
    monkeypatch.setattr(flv, "_WINDOW", video.stat().st_size // 4)
    return video


def test_sparse_flv_decodes_actual_keyframe(tmp_path, sparse_flv_video):
    from vodmark.sources import flv
    from vodmark.ffmpeg import extract_frame

    video = sparse_flv_video
    reader = flv.SparseFLV.open(video, 30)
    assert reader is not None
    mini = tmp_path / "key.flv"
    assert reader.sample(25, mini) in (24, 26)
    assert mini.stat().st_size < video.stat().st_size // 10
    assert extract_frame(mini, 0, tmp_path / "key.jpg")


@pytest.mark.parametrize("reported", [8757.692, 1392.243])
def test_flv_duration_distinguishes_end_timestamp_from_span(tmp_path, monkeypatch, reported):
    from vodmark import ffmpeg

    video = tmp_path / "offset.flv"
    end = 8757692
    tag = b"\x09\x00\x00\x01" + end.to_bytes(4, "big")[1:] + b"\0\0\0\0\x17"
    video.write_bytes(b"FLV\x01\x01\0\0\0\x09\0\0\0\0" + tag + len(tag).to_bytes(4, "big"))

    class Probe:
        returncode = 0

        def __init__(self, cmd, **kwargs):
            self.cmd = cmd

        def communicate(self, timeout):
            if "json" in self.cmd:
                return json.dumps({"format": {"duration": str(reported), "start_time": "7365.449"}}), ""
            return str(reported), ""

    monkeypatch.setattr(ffmpeg, "_require_binary", lambda name: name)
    monkeypatch.setattr(ffmpeg.subprocess, "Popen", Probe)
    assert ffmpeg.probe_duration(video) == 1392


def test_refinement_leaves_time_for_non_interruptible_ocr(tmp_path, monkeypatch):
    from vodmark.sources import local

    video = tmp_path / "clock.mp4"
    video.touch()
    now = 0.0

    class SlowClock:
        def read_clock(self, crop):
            nonlocal now
            now += 3.1
            return _FakeClockOCR({0: 0, 600: 600}).read_clock(crop)

    def grab(path, ts, out, timeout_sec):
        nonlocal now
        if out.name.startswith("bin_"):
            now += min(30.9, timeout_sec)
            if timeout_sec <= 30.9:
                return False
        _make_frame(out, ts, in_game=True)
        return True

    monkeypatch.setattr(local, "probe_duration", lambda *a, **kw: 900)
    monkeypatch.setattr(local, "extract_frame", grab)
    monkeypatch.setattr(local, "time", type("Clock", (), {"monotonic": lambda: now}))
    result = extract_local_video(
        video, PipelineConfig(coarse_step_sec=600, max_workers=1, total_timeout_sec=40,
                              frame_timeout_sec=40),
        out_dir=tmp_path, ocr_backend=SlowClock(),
    )
    assert result.partial and now <= 35
    assert result.hud_strip_segment_indices == [1]


def test_adaptive_spacing_alone_is_not_partial(tmp_path, monkeypatch):
    from vodmark.sources import local

    video = tmp_path / "adaptive.mp4"
    video.touch()
    now = 0.0

    def grab(path, ts, out, timeout_sec):
        nonlocal now
        now += 2
        _make_frame(out, ts, in_game=False)
        return True

    monkeypatch.setattr(local, "probe_duration", lambda *a, **kw: 3599)
    monkeypatch.setattr(local, "extract_frame", grab)
    monkeypatch.setattr(local, "time", type("Clock", (), {"monotonic": lambda: now}))
    result = extract_local_video(
        video, PipelineConfig(coarse_step_sec=120, max_workers=1, total_timeout_sec=40),
        ocr_backend=_FakeClockOCR({}),
    )
    assert not result.partial and result.partial_reasons == []
    assert result.adaptive and result.effective_step_sec > 120
    assert result.planned_samples == 30
    assert 2 < result.successful_samples == result.attempted_samples < 30
    assert result.stage_timings["frame_extraction"] == now
    assert AnalysisResult.from_dict(result.to_dict()) == result


@pytest.mark.parametrize("delay,reason", [(3.5, "coarse_budget_exhausted"), (4.1, "coarse_ocr_timeout")])
def test_diagnostics_distinguish_ocr_deadline_from_estimate(tmp_path, monkeypatch, delay, reason):
    from vodmark.sources import local

    video = tmp_path / "slow.mp4"
    video.touch()
    now = 0.0

    class SlowClock:
        def read_clock(self, crop):
            nonlocal now
            now += delay
            return None

    def grab(path, ts, out, timeout_sec):
        _make_frame(out, ts, in_game=False)
        return True

    monkeypatch.setattr(local, "probe_duration", lambda *a, **kw: 900)
    monkeypatch.setattr(local, "extract_frame", grab)
    monkeypatch.setattr(local, "time", type("Clock", (), {"monotonic": lambda: now}))
    result = extract_local_video(
        video, PipelineConfig(max_workers=1, total_timeout_sec=10), ocr_backend=SlowClock()
    )
    assert result.partial and not result.adaptive
    assert result.partial_reasons == [reason]
    assert result.attempted_samples == 2
    assert result.successful_samples == (1 if delay > 4 else 2)
    assert result.stage_timings["ocr"] == 2 * delay

def test_sparse_flv_recovers_bad_first_keyframe(tmp_path, sparse_flv_video, caplog):
    from vodmark.sources import flv, local

    video = sparse_flv_video
    data = bytearray(video.read_bytes())
    pos, _, tag = next(flv._tags(data, 1))
    # Keep the FLV tag and its timestamp intact, corrupt only the AVC payload.
    data[pos + 16:pos + len(tag) - 4] = bytes(len(tag) - 20)
    video.write_bytes(data)
    reader = flv.SparseFLV.open(video, 30)
    assert reader is not None
    caplog.set_level(logging.INFO, logger="vodmark.extraction")
    out = tmp_path / "f_0.jpg"
    assert local._sample_frame(video, 0, out, reader, None, 5, None) == 2
    with Image.open(out) as img:
        img.verify()
    assert "frame_recovered" in caplog.text
    assert "ffmpeg_failure" in caplog.text


@pytest.mark.parametrize("delay,expected", [(2, [5, 3]), (5, [5])])
def test_first_frame_retry_shares_timeout(tmp_path, monkeypatch, delay, expected):
    from vodmark.sources import local

    now = 0.0
    calls = []

    class Reader:
        def sample(self, target, dest):
            return 0

        def next_keyframe(self, dest):
            return 2

    def fail(path, ts, out, timeout_sec):
        nonlocal now
        calls.append(timeout_sec)
        now += delay
        return False

    monkeypatch.setattr(local, "time", type("Clock", (), {"monotonic": lambda: now}))
    monkeypatch.setattr(local, "extract_frame", fail)
    assert local._sample_frame(tmp_path / "v.flv", 0, tmp_path / "f_0.jpg", Reader(), None, 5, None) is None
    assert calls == expected
