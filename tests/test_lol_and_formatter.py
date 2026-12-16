from PIL import Image

from vodmark.formatter import (
    format_bilibili_chapters,
    format_identify_bilibili,
    format_identify_json,
    format_timestamp,
)
from vodmark.games.lol import (
    FrameObservation,
    cluster_clock_observations,
    is_lol_hud_present,
    segment_hud_observations,
)
from vodmark.models import AnalysisResult, GameSegment
from vodmark.ocr import parse_clock_text
from vodmark.vlm import ChampionGuess, backfill_champions


def test_parse_clock_text() -> None:
    assert parse_clock_text("05:12") == (312, "05:12")
    assert parse_clock_text("KDA 3/1/4  24:09") == (1449, "24:09")
    assert parse_clock_text("12.34") == (754, "12:34")
    assert parse_clock_text("99:99") is None
    assert parse_clock_text("no clock here") is None


def test_cluster_clock_observations_two_games_with_alt_tab() -> None:
    obs = [
        FrameObservation(ts=360, clock_sec=4, hud_in_game=True),
        FrameObservation(ts=420, clock_sec=64, hud_in_game=True),
        FrameObservation(ts=480, clock_sec=None, hud_in_game=False),  # alt-tab
        FrameObservation(ts=540, clock_sec=184, hud_in_game=True),
        # Game 2 starts at 1619 (26:59) and continues to end of 3600s part
        FrameObservation(ts=1620, clock_sec=1, hud_in_game=True),
        FrameObservation(ts=2400, clock_sec=781, hud_in_game=False),  # shop open
        FrameObservation(ts=3540, clock_sec=1921, hud_in_game=True),
    ]
    segs = cluster_clock_observations(obs, video_duration_sec=3600)
    assert len(segs) == 2
    assert segs[0].start_sec == 356
    assert segs[0].end_sec == 540
    assert segs[0].continues_to_next_part is False

    assert segs[1].start_sec == 1619
    assert segs[1].end_sec == 3540
    assert segs[1].continues_to_next_part is True


def test_segment_hud_observations_merges_short_alt_tab() -> None:
    obs = [
        FrameObservation(ts=t, hud_in_game=(t not in (420, 426, 432)))
        for t in range(360, 600, 6)
    ]
    segs = segment_hud_observations(obs, gap_merge_sec=48, min_game_duration_sec=120)
    assert len(segs) == 1
    assert segs[0].start_sec == 360
    assert segs[0].end_sec == 594


def test_format_bilibili_chapters() -> None:
    assert format_timestamp(356) == "05:56"
    assert format_timestamp(3661) == "01:01:01"

    res = AnalysisResult(
        source="demo.mp4",
        source_type="local",
        duration_sec=3600,
        segments=[
            GameSegment(index=1, start_sec=356, end_sec=1284, champion="岩雀"),
            GameSegment(
                index=2,
                start_sec=1619,
                end_sec=3598,
                champion="岩雀",
                continues_to_next_part=True,
            ),
        ],
    )
    out = format_bilibili_chapters(res)
    assert out == "05:56 第1局 岩雀（至 21:24）\n26:59 第2局 岩雀（跨至下一P）"


def test_is_lol_hud_present_rejects_non_lol_green_scenes() -> None:
    # 1. Valid LoL-like HUD: dark bottom frame + horizontal green HP bar + blue mana bar
    lol_img = Image.new("RGB", (320, 180), (15, 18, 25))
    for x in range(125, 178):
        for y in range(166, 170):
            lol_img.putpixel((x, y), (25, 200, 35))
        for y in range(170, 173):
            lol_img.putpixel((x, y), (25, 95, 210))
    assert is_lol_hud_present(lol_img) is True

    # 2. Low-HP LoL HUD (~15% width green bar + blue mana bar + dark HUD)
    low_hp = Image.new("RGB", (320, 180), (15, 18, 25))
    for x in range(125, 136):
        for y in range(166, 170):
            low_hp.putpixel((x, y), (25, 200, 35))
    for x in range(125, 175):
        for y in range(170, 173):
            low_hp.putpixel((x, y), (25, 95, 210))
    assert is_lol_hud_present(low_hp) is True

    # 3. Full green tablecloth / grass meadow covering ROI -> rejected
    green_table = Image.new("RGB", (320, 180), (30, 165, 50))
    assert is_lol_hud_present(green_table) is False

    # 4. Bright outdoor/UI background with a green band (no dark HUD framing) -> rejected
    bright_scene = Image.new("RGB", (320, 180), (220, 225, 235))
    for x in range(125, 178):
        for y in range(166, 170):
            bright_scene.putpixel((x, y), (25, 200, 35))
    assert is_lol_hud_present(bright_scene) is False

    # 5. Narrow vertical green stripe on dark background -> rejected
    vertical_bar = Image.new("RGB", (320, 180), (15, 18, 25))
    for x in range(120, 124):
        for y in range(162, 176):
            vertical_bar.putpixel((x, y), (25, 200, 35))
    assert is_lol_hud_present(vertical_bar) is False


def test_backfill_champions_filters_non_lol_and_reindexes() -> None:
    segments = [
        GameSegment(index=1, start_sec=100, end_sec=400),
        GameSegment(index=2, start_sec=600, end_sec=1500),
        GameSegment(index=3, start_sec=1800, end_sec=2700),
    ]
    guesses = [
        ChampionGuess(index=1, champion_zh=None, champion_en=None, is_lol=False),
        ChampionGuess(index=2, champion_zh="岩雀", champion_en="Taliyah", is_lol=True),
    ]
    # Strip 1 -> segment 1 (rejected), Strip 2 -> segment 3 (kept); segment 2 had no strip (kept)
    backfill_champions(segments, guesses, hud_strip_segment_indices=[1, 3])
    assert len(segments) == 2
    assert [(s.index, s.start_sec, s.champion) for s in segments] == [
        (1, 600, None),
        (2, 1800, "岩雀"),
    ]

    # All rejected -> empty segments
    only_fake = [GameSegment(index=1, start_sec=100, end_sec=500)]
    backfill_champions(
        only_fake,
        [ChampionGuess(index=1, champion_zh=None, champion_en=None, is_lol=False)],
        hud_strip_segment_indices=[1],
    )
    assert only_fake == []
    res = AnalysisResult(source="x.mp4", source_type="local", duration_sec=1200, segments=only_fake)
    assert format_bilibili_chapters(res) == "# No matches detected"


def test_format_identify_filters_non_lol() -> None:
    guesses = [
        ChampionGuess(index=1, champion_zh=None, champion_en=None, is_lol=False),
        ChampionGuess(index=2, champion_zh="盲僧", champion_en="Lee Sin", is_lol=True),
    ]
    assert format_identify_bilibili(guesses) == "第1局 盲僧"
    assert format_identify_bilibili([guesses[0]]) == "# No champions identified"

    raw_json = format_identify_json(
        hud_image_path="/tmp/hud.jpg",
        game_count=2,
        model="test",
        guesses=guesses,
        vlm_tokens={"total_tokens": 100},
    )
    assert '"is_lol": false' in raw_json


def test_identify_lol_champions_parses_is_lol_and_defaults_true(monkeypatch) -> None:
    import json
    from vodmark.vlm import VLMConfig, identify_lol_champions

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    vlm_reply = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "games": [
                                {
                                    "index": 1,
                                    "is_lol": False,
                                    "champion_zh": "不应保留",
                                    "champion_en": "ShouldDrop",
                                },
                                {
                                    "index": 2,
                                    "is_lol": True,
                                    "champion_zh": "岩雀",
                                    "champion_en": "Taliyah",
                                },
                                {
                                    "index": 3,
                                    "champion_zh": "盲僧",
                                    "champion_en": "Lee Sin",
                                },
                            ]
                        }
                    )
                }
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
    }
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=45.0: _FakeResp(vlm_reply))

    img = Image.new("RGB", (200, 60), (0, 0, 0))
    cfg = VLMConfig(base_url="https://example.invalid/v1", api_key="k", model="m")
    guesses, tokens = identify_lol_champions(img, 3, cfg)
    assert tokens["total_tokens"] == 30
    assert guesses == [
        ChampionGuess(index=1, champion_zh=None, champion_en=None, is_lol=False),
        ChampionGuess(index=2, champion_zh="岩雀", champion_en="Taliyah", is_lol=True),
        ChampionGuess(index=3, champion_zh="盲僧", champion_en="Lee Sin", is_lol=True),
    ]
