from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from vodmark.cli import build_parser, main
from vodmark.ffmpeg import extract_frame, probe_duration
from vodmark.games.lol import save_compact_hud_jpeg
from vodmark.models import SCHEMA_VERSION, AnalysisResult, GameSegment, PipelineConfig
from vodmark.sources.local import extract_local_video
from vodmark.vlm import ChampionGuess, VLMConfig


class _FakeClockOCR:
    """Deterministic OCR stub driven by frame image color encoding."""

    def __init__(self, clock_by_ts: dict[int, int | None]) -> None:
        self._clock_by_ts = clock_by_ts

    def read_clock(self, crop: Image.Image) -> tuple[int, str] | None:
        # Read encoded timestamp from pixel (0, 0) written by fake extract_frame.
        r, g, b = crop.convert("RGB").getpixel((0, 0))
        ts = r * 256 + g
        sec = self._clock_by_ts.get(ts)
        if sec is None:
            return None
        return sec, f"{sec // 60:02d}:{sec % 60:02d}"


def _make_fake_frame(out_path: str | Path, ts: int, in_game: bool) -> None:
    """Create a 320x180 RGB JPEG encoding ts in top-right clock ROI and optional green HP bar."""
    img = Image.new("RGB", (320, 180), (20, 20, 30))
    # Encode ts in top-right clock ROI (x >= 288, y < 10)
    r = (ts // 256) % 256
    g = ts % 256
    for x in range(288, 320):
        for y in range(0, 11):
            img.putpixel((x, y), (r, g, 0))
    if in_game:
        # Draw green HP bar inside BOTTOM_HP_BAR_ROI (x: 36%-58%, y: 90%-98%)
        for x in range(120, 180):
            for y in range(164, 174):
                img.putpixel((x, y), (20, 200, 30))
    img.save(out_path, format="JPEG", quality=100)


# ---------------------------------------------------------------------------
# 1. CLI argument parsing tests
# ---------------------------------------------------------------------------


def test_cli_parser_extract_defaults_and_options() -> None:
    parser = build_parser()
    args = parser.parse_args(["extract", "demo.mp4"])
    assert args.command == "extract"
    assert args.video == "demo.mp4"
    assert args.out_dir is None
    assert args.hud_out is None
    assert args.step == 60
    assert args.min_duration == 600
    assert args.max_hud_bytes == 100_000
    assert args.frame_timeout == 10.0

    args2 = parser.parse_args(
        [
            "extract",
            "demo.mp4",
            "--out-dir",
            "/tmp/out",
            "--hud-out",
            "/tmp/custom.jpg",
            "--step",
            "120",
            "--min-duration",
            "300",
        ]
    )
    assert args2.out_dir == "/tmp/out"
    assert args2.hud_out == "/tmp/custom.jpg"
    assert args2.step == 120
    assert args2.min_duration == 300


def test_cli_parser_identify_and_analyze() -> None:
    parser = build_parser()

    args_id = parser.parse_args(["identify", "hud.jpg", "--games", "2", "--format", "bilibili"])
    assert args_id.command == "identify"
    assert args_id.hud_image == "hud.jpg"
    assert args_id.games == 2
    assert args_id.probe is None
    assert args_id.format == "bilibili"

    args_probe = parser.parse_args(
        ["identify", "--probe", "segments.json", "--out", "filled.json", "--vlm-model", "test/model"]
    )
    assert args_probe.command == "identify"
    assert args_probe.hud_image is None
    assert args_probe.probe == "segments.json"
    assert args_probe.out == "filled.json"
    assert args_probe.vlm_model == "test/model"

    args_an = parser.parse_args(["analyze", "demo.mp4", "--vlm", "--step", "120", "--format", "bilibili"])
    assert args_an.command == "analyze"
    assert args_an.target == "demo.mp4"
    assert args_an.vlm is True
    assert args_an.step == 120
    assert args_an.format == "bilibili"


def test_cli_identify_argument_validation_errors(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc1:
        main(["identify"])
    assert exc1.value.code == 2
    assert "requires either" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc2:
        main(["identify", "hud.jpg"])
    assert exc2.value.code == 2
    assert "--games" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 2. FFmpeg / FFprobe safety tests (-nostdin, stdin=DEVNULL, timeout)
# ---------------------------------------------------------------------------


def test_ffmpeg_and_ffprobe_enforce_safe_subprocess_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[dict[str, Any]] = []

    class FakePopen:
        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            self.cmd = cmd
            self.kwargs = kwargs
            self.pid = 4242
            self.returncode = 0
            calls.append({"cmd": cmd, "kwargs": kwargs, "timeouts": []})

        def communicate(self, timeout: float | None = None) -> tuple[str | None, str | None]:
            calls[-1]["timeouts"].append(timeout)
            if "ffprobe" in self.cmd[0]:
                return '{"format":{"duration":"1800.5","start_time":"0"}}', ""
            Path(self.cmd[-1]).write_bytes(b"fake-jpg")
            return None, None

        def kill(self) -> None:
            pass

    monkeypatch.setattr("vodmark.ffmpeg._require_binary", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr("vodmark.ffmpeg.subprocess.Popen", FakePopen)

    dur = probe_duration(tmp_path / "v.mp4", timeout_sec=7.5)
    assert dur == 1800
    assert calls[0]["kwargs"]["stdin"] is subprocess.DEVNULL
    assert calls[0]["kwargs"]["start_new_session"] is True
    assert calls[0]["timeouts"] == [7.5]

    out_frame = tmp_path / "f.jpg"
    ok = extract_frame(tmp_path / "v.mp4", 120, out_frame, timeout_sec=6.0)
    assert ok is True
    assert "-nostdin" in calls[1]["cmd"]
    assert calls[1]["kwargs"]["stdin"] is subprocess.DEVNULL
    assert calls[1]["kwargs"]["start_new_session"] is True
    assert calls[1]["timeouts"] == [6.0]


def test_ffmpeg_and_ffprobe_timeout_handling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    killpg_calls: list[tuple[int, int]] = []

    class FakeTimeoutPopen:
        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            self.cmd = cmd
            self.pid = 5151
            self.returncode = -9
            self._timed_out = False

        def communicate(self, timeout: float | None = None) -> tuple[str | None, str | None]:
            if not self._timed_out:
                self._timed_out = True
                raise subprocess.TimeoutExpired(cmd=self.cmd, timeout=timeout or 0)
            return "", ""

        def kill(self) -> None:
            pass

    monkeypatch.setattr("vodmark.ffmpeg._require_binary", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr("vodmark.ffmpeg.subprocess.Popen", FakeTimeoutPopen)
    monkeypatch.setattr("vodmark.ffmpeg.os.getpgid", lambda pid: pid)
    monkeypatch.setattr(
        "vodmark.ffmpeg.os.killpg",
        lambda pgid, sig: killpg_calls.append((pgid, int(sig))),
    )

    with pytest.raises(RuntimeError, match="timed out"):
        probe_duration(tmp_path / "v.mp4", timeout_sec=3.0)

    assert extract_frame(tmp_path / "v.mp4", 60, tmp_path / "f.jpg", timeout_sec=3.0) is False
    assert len(killpg_calls) == 2
    assert all(pgid == 5151 for pgid, _ in killpg_calls)


# ---------------------------------------------------------------------------
# 3. HUD compact JPEG compression test (< 100 KB)
# ---------------------------------------------------------------------------


def test_save_compact_hud_jpeg_enforces_size_budget(tmp_path: Path) -> None:
    rng = random.Random(42)
    # Noisy 800x600 image (simulates 3-4 stacked HUD strips) that exceeds 100 KB at high quality
    img = Image.new("RGB", (800, 600))
    img.putdata(
        [(rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255)) for _ in range(800 * 600)]
    )
    out = tmp_path / "hud.jpg"
    size_bytes = save_compact_hud_jpeg(img, out, max_bytes=100_000)
    assert out.is_file()
    assert size_bytes == out.stat().st_size
    assert size_bytes <= 100_000


# ---------------------------------------------------------------------------
# 4. Extract stage tests (0-token, keyless, normal / short / empty VOD)
# ---------------------------------------------------------------------------


def test_extract_local_video_normal_two_games_keyless(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = tmp_path / "stream.mp4"
    video.write_bytes(b"placeholder")
    out_dir = tmp_path / "probe_out"

    # Clear all VLM env vars to prove extract has zero API key dependency
    for key in (
        "VODMARK_VLM_BASE_URL",
        "VODMARK_VLM_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "T630_KEYGW_OPENROUTER_V1_BASE_URL",
        "T630_KEYGW_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)

    # Game 1: starts at 300s (samples at 360, 420, 480); Game 2: starts at 1200s (samples at 1260, 1320, 1380)
    clock_by_ts: dict[int, int | None] = {
        360: 60,
        420: 120,
        480: 180,
        1260: 60,
        1320: 120,
        1380: 180,
    }

    def fake_extract(
        video_path: str | Path,
        ts: int,
        out_path: str | Path,
        timeout_sec: float = 10.0,
    ) -> bool:
        in_game = (300 <= ts <= 500) or (1200 <= ts <= 1400)
        _make_fake_frame(out_path, ts, in_game=in_game)
        return True

    monkeypatch.setattr("vodmark.sources.local.probe_duration", lambda p, timeout_sec=10.0: 1800)
    monkeypatch.setattr("vodmark.sources.local.extract_frame", fake_extract)

    res = extract_local_video(
        video,
        config=PipelineConfig(coarse_step_sec=60, min_duration_sec=600, max_workers=2),
        out_dir=out_dir,
        ocr_backend=_FakeClockOCR(clock_by_ts),
    )

    assert res.schema_version == SCHEMA_VERSION
    assert res.skipped is False
    assert res.duration_sec == 1800
    assert len(res.segments) == 2
    assert res.segments[0].start_sec == 300
    assert res.segments[1].start_sec == 1200
    assert res.hud_strips_count == 2
    assert res.vlm_tokens is None
    assert res.hud_image_path == str((out_dir / "hud.jpg").resolve())
    assert (out_dir / "hud.jpg").is_file()
    assert (out_dir / "hud.jpg").stat().st_size < 100_000

    seg_json_path = out_dir / "segments.json"
    assert seg_json_path.is_file()
    data = json.loads(seg_json_path.read_text(encoding="utf-8"))
    for required_key in (
        "schema_version",
        "source",
        "duration_sec",
        "skipped",
        "segments",
        "hud_image_path",
        "hud_strips_count",
    ):
        assert required_key in data
    assert data["hud_strips_count"] == 2
    assert len(data["segments"]) == 2


def test_extract_short_clip_skipped_and_no_hud_written(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = tmp_path / "short.mp4"
    video.write_bytes(b"placeholder")
    out_dir = tmp_path / "short_out"

    monkeypatch.setattr("vodmark.sources.local.probe_duration", lambda p, timeout_sec=10.0: 240)
    monkeypatch.setattr(
        "vodmark.sources.local.extract_frame",
        lambda *a, **kw: pytest.fail("extract_frame must not be called for short clips"),
    )

    res = extract_local_video(video, out_dir=out_dir)
    assert res.skipped is True
    assert res.duration_sec == 240
    assert res.segments == []
    assert res.hud_image_path is None
    assert res.hud_strips_count == 0
    assert (out_dir / "segments.json").is_file()
    assert not (out_dir / "hud.jpg").exists()


def test_extract_empty_matches_long_vod(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = tmp_path / "chatting.mp4"
    video.write_bytes(b"placeholder")
    out_dir = tmp_path / "empty_out"

    def fake_extract(
        video_path: str | Path,
        ts: int,
        out_path: str | Path,
        timeout_sec: float = 10.0,
    ) -> bool:
        _make_fake_frame(out_path, ts, in_game=False)
        return True

    monkeypatch.setattr("vodmark.sources.local.probe_duration", lambda p, timeout_sec=10.0: 900)
    monkeypatch.setattr("vodmark.sources.local.extract_frame", fake_extract)

    res = extract_local_video(
        video,
        config=PipelineConfig(coarse_step_sec=120, min_duration_sec=600, max_workers=2),
        out_dir=out_dir,
        ocr_backend=_FakeClockOCR({}),
    )
    assert res.skipped is False
    assert res.segments == []
    assert res.hud_image_path is None
    assert res.hud_strips_count == 0
    assert (out_dir / "segments.json").is_file()
    assert not (out_dir / "hud.jpg").exists()


# ---------------------------------------------------------------------------
# 5. Identify stage tests (--probe backfill, standalone, boundaries, env)
# ---------------------------------------------------------------------------


def test_vlm_config_env_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "VODMARK_VLM_BASE_URL",
        "VODMARK_VLM_API_KEY",
        "VODMARK_VLM_MODEL",
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "T630_KEYGW_OPENROUTER_V1_BASE_URL",
        "T630_KEYGW_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)

    with pytest.raises(RuntimeError, match="VLM credentials missing"):
        VLMConfig.from_env()

    # T630 KeyGW fallback
    monkeypatch.setenv("T630_KEYGW_OPENROUTER_V1_BASE_URL", "http://keygw.local/v1/")
    monkeypatch.setenv("T630_KEYGW_API_KEY", "kgw-key")
    cfg_kgw = VLMConfig.from_env()
    assert cfg_kgw.base_url == "http://keygw.local/v1"
    assert cfg_kgw.api_key == "kgw-key"

    # OPENAI_* overrides KeyGW
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "oai-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")
    cfg_oai = VLMConfig.from_env()
    assert cfg_oai.base_url == "https://api.openai.com/v1"
    assert cfg_oai.api_key == "oai-key"
    assert cfg_oai.model == "gpt-4o-mini"

    # VODMARK_VLM_* overrides OPENAI_*
    monkeypatch.setenv("VODMARK_VLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("VODMARK_VLM_API_KEY", "vm-key")
    monkeypatch.setenv("VODMARK_VLM_MODEL", "google/gemini-3.5-flash-lite")
    cfg_vm = VLMConfig.from_env(model_override="custom/slug")
    assert cfg_vm.base_url == "https://openrouter.ai/api/v1"
    assert cfg_vm.api_key == "vm-key"
    assert cfg_vm.model == "custom/slug"


def test_cli_identify_probe_backfills_json_and_bilibili(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hud = tmp_path / "hud.jpg"
    Image.new("RGB", (400, 120), (10, 20, 30)).save(hud, format="JPEG")

    probe = AnalysisResult(
        source="/data/vod.mp4",
        source_type="local",
        duration_sec=3600,
        hud_image_path=str(hud),
        hud_strips_count=2,
        segments=[
            GameSegment(index=1, start_sec=356, end_sec=1284),
            GameSegment(index=2, start_sec=1619, end_sec=3598, continues_to_next_part=True),
        ],
    )
    probe_path = tmp_path / "segments.json"
    probe_path.write_text(json.dumps(probe.to_dict(), ensure_ascii=False), encoding="utf-8")
    out_path = tmp_path / "segments_filled.json"

    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    def fake_vlm(stacked_hud: Image.Image, game_count: int, config: VLMConfig) -> tuple[list[ChampionGuess], dict[str, int]]:
        assert game_count == 2
        return (
            [
                ChampionGuess(index=1, champion_zh="岩雀", champion_en="Taliyah"),
                ChampionGuess(index=2, champion_zh="盲僧", champion_en="Lee Sin"),
            ],
            {"prompt_tokens": 350, "completion_tokens": 45, "total_tokens": 395},
        )

    monkeypatch.setattr("vodmark.vlm.identify_lol_champions", fake_vlm)

    rc = main(["identify", "--probe", str(probe_path), "--out", str(out_path), "--format", "json"])
    assert rc == 0
    stdout_data = json.loads(capsys.readouterr().out)
    assert stdout_data["schema_version"] == SCHEMA_VERSION
    assert stdout_data["segments"][0]["champion"] == "岩雀"
    assert stdout_data["segments"][0]["champion_en"] == "Taliyah"
    assert stdout_data["segments"][1]["champion"] == "盲僧"
    assert stdout_data["segments"][1]["champion_en"] == "Lee Sin"
    assert stdout_data["vlm_tokens"]["total_tokens"] == 395

    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved == stdout_data

    # Also verify --format bilibili
    rc2 = main(["identify", "--probe", str(probe_path), "--format", "bilibili"])
    assert rc2 == 0
    bili_out = capsys.readouterr().out.strip()
    assert bili_out == "05:56 第1局 岩雀（至 21:24）\n26:59 第2局 盲僧（跨至下一P）"


def test_cli_identify_probe_skips_vlm_on_skipped_or_empty_segments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # No API key set; VLM must NOT be called at all
    for key in ("VODMARK_VLM_API_KEY", "OPENAI_API_KEY", "T630_KEYGW_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(
        "vodmark.vlm.identify_lol_champions",
        lambda *a, **kw: pytest.fail("VLM must not be called for skipped/empty probe"),
    )

    skipped_probe = AnalysisResult(
        source="/data/short.mp4",
        source_type="local",
        duration_sec=180,
        skipped=True,
        skip_reason="duration_below_threshold (180s < 600s)",
    )
    p1 = tmp_path / "skipped.json"
    p1.write_text(json.dumps(skipped_probe.to_dict()), encoding="utf-8")
    assert main(["identify", "--probe", str(p1)]) == 0
    d1 = json.loads(capsys.readouterr().out)
    assert d1["skipped"] is True
    assert d1["vlm_tokens"] is None

    empty_probe = AnalysisResult(
        source="/data/empty.mp4",
        source_type="local",
        duration_sec=1200,
        skipped=False,
        segments=[],
    )
    p2 = tmp_path / "empty.json"
    p2.write_text(json.dumps(empty_probe.to_dict()), encoding="utf-8")
    assert main(["identify", "--probe", str(p2), "--format", "bilibili"]) == 0
    assert capsys.readouterr().out.strip() == "# No matches detected"


def test_cli_identify_standalone_hud_image(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hud = tmp_path / "hud.jpg"
    Image.new("RGB", (400, 120), (10, 20, 30)).save(hud, format="JPEG")

    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(
        "vodmark.vlm.identify_lol_champions",
        lambda img, n, cfg: (
            [ChampionGuess(index=1, champion_zh="阿狸", champion_en="Ahri")],
            {"prompt_tokens": 200, "completion_tokens": 20, "total_tokens": 220},
        ),
    )

    assert main(["identify", str(hud), "--games", "1", "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["schema_version"] == SCHEMA_VERSION
    assert data["game_count"] == 1
    assert data["games"] == [{"index": 1, "champion": "阿狸", "champion_en": "Ahri"}]
    assert data["vlm_tokens"]["total_tokens"] == 220

    assert main(["identify", str(hud), "--games", "1", "--format", "bilibili"]) == 0
    assert capsys.readouterr().out.strip() == "第1局 阿狸"


def test_cli_analyze_backward_compatible(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_res = AnalysisResult(
        source=str(tmp_path / "demo.mp4"),
        source_type="local",
        duration_sec=1800,
        segments=[GameSegment(index=1, start_sec=120, end_sec=1500, champion="岩雀")],
    )
    monkeypatch.setattr("vodmark.cli.analyze_local_video", lambda *a, **kw: fake_res)
    assert main(["analyze", str(tmp_path / "demo.mp4"), "--format", "bilibili"]) == 0
    assert capsys.readouterr().out.strip() == "02:00 第1局 岩雀（至 25:00）"


def test_clock_segment_refinement_ignores_post_game_green_hud(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video = tmp_path / "post_game_switch.mp4"
    video.write_bytes(b"placeholder")

    # Clock present at 360, 420, 480; after 480 the streamer switches to another game
    # that still has a green bar (in_game=True) but NO top-right LoL clock.
    clock_by_ts: dict[int, int | None] = {360: 60, 420: 120, 480: 180}

    def fake_extract(
        video_path: str | Path,
        ts: int,
        out_path: str | Path,
        timeout_sec: float = 10.0,
    ) -> bool:
        img = Image.new("RGB", (320, 180), (20, 20, 30))
        r = (ts // 256) % 256
        g = ts % 256
        for x in range(288, 320):
            for y in range(0, 11):
                img.putpixel((x, y), (r, g, 0))
        if 300 <= ts <= 600:
            for x in range(120, 180):
                for y in range(164, 174):
                    img.putpixel((x, y), (20, 200, 30))
        img.save(out_path, format="PNG")
        return True

    monkeypatch.setattr("vodmark.sources.local.probe_duration", lambda p, timeout_sec=10.0: 900)
    monkeypatch.setattr("vodmark.sources.local.extract_frame", fake_extract)

    res = extract_local_video(
        video,
        config=PipelineConfig(coarse_step_sec=60, min_duration_sec=600, max_workers=2),
        ocr_backend=_FakeClockOCR(clock_by_ts),
    )
    assert len(res.segments) == 1
    assert res.segments[0].detection_method == "clock_ocr"
    assert res.segments[0].end_sec == 480
