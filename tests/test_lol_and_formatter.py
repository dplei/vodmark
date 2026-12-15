from vodmark.formatter import format_bilibili_chapters, format_timestamp
from vodmark.games.lol import (
    FrameObservation,
    cluster_clock_observations,
    segment_hud_observations,
)
from vodmark.models import AnalysisResult, GameSegment
from vodmark.ocr import parse_clock_text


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
