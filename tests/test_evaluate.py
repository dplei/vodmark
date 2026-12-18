import json

import numpy as np
import pytest
from PIL import Image

from vodmark.evaluate import evaluate, match_intervals


def test_one_to_one_and_threshold():
    assert match_intervals([(0, 80), (0, 79)], [(0, 100)]) == {0: 0}
    # The flexible prediction must leave the only possible match for the second.
    assert match_intervals([(0, 100), (0, 85)], [(0, 100), (10, 110)]) == {1: 0, 0: 1}


def test_offline_hud_replay(tmp_path):
    pixels = np.random.default_rng(42).integers(0, 255, (3, 4, 8, 8, 3), dtype=np.uint8)
    index = tmp_path / "index.npz"
    np.savez(index, version="15.1.1", ids=["Sylas", "Jayce", "Jax"],
             names=["塞拉斯", "杰斯", "贾克斯"], icons=pixels)
    hud = Image.new("RGB", (800, 400))
    for i, tile in enumerate(pixels[0]):
        hud.paste(Image.fromarray(tile).resize((40, 40)), (320 + i * 50, 110))
    hud.save(tmp_path / "private.jpg", quality=85)
    sample = dict(id="a", group="g", hud="private.jpg", rows=["Sylas", "Jayce"],
                  replay=dict(indices=[1], games=[dict(index=1, is_lol=True,
                              champion_en="Jayce", champion_zh="杰斯")], tokens=75))
    report = evaluate([sample], tmp_path, index)
    metrics = report["groups"]["holdout/hud/replay"]
    assert metrics["direct_rate"]["value"] == .5
    assert metrics["direct_accuracy"]["value"] == 1
    assert metrics["all_accuracy"]["value"] == 1
    assert metrics["tokens"] == 75
    assert "recall" not in metrics
    assert "private.jpg" not in json.dumps(report)
    sample["replay"]["indices"] = [0]
    with pytest.raises(ValueError):
        evaluate([sample], tmp_path, index)


def test_missed_video_and_group_leakage(tmp_path):
    (tmp_path / "bad.flv").write_bytes(b"broken")
    sample = dict(id="a", group="g", video="bad.flv", games=[
        dict(start_sec=0, end_sec=60, champion="Jayce", continues_from_prev_part=True)])
    metrics = evaluate([sample], tmp_path)["groups"]["holdout/video/off"]
    assert metrics["recall"]["value"] == 0
    assert metrics["precision"]["value"] is None
    assert metrics["failure_rate"]["value"] == 1
    with pytest.raises(ValueError):
        evaluate([sample, dict(sample, id="b", split="tune")], tmp_path)


def test_mixed_accuracy_and_false_skip(tmp_path, monkeypatch):
    from vodmark.resolve import Material

    games = [dict(start_sec=0, end_sec=100, champion="Jayce", continues_from_prev_part=True),
             dict(start_sec=300, end_sec=490, champion="Jax")]
    predicted = [dict(start_sec=5, end_sec=95, continues_from_prev_part=True,
                      continues_to_next_part=False),
                 dict(start_sec=120, end_sec=250, continues_from_prev_part=False,
                      continues_to_next_part=False)]
    samples = []
    for part in ("mixed", "skip"):
        (tmp_path / part).write_text(part)
        samples.append(dict(id=part, group="g", video=part, games=games,
                            other=[dict(start_sec=110, end_sec=270, label="replay")]))

    def extract(path, part, workers, timings):
        if part == "skip":
            return Material(part, [], [], None, "", "skipped", "no_matches_detected"), 720, False
        return Material(part, predicted, [], None, "", "ready", None), 720, True

    monkeypatch.setattr("vodmark.evaluate._extract", extract)
    stats = evaluate(samples, tmp_path)["groups"]["holdout/video/off"]
    assert stats["precision"]["value"] == .5
    assert stats["recall"]["value"] == .25
    assert stats["missed"] == 3 and stats["false_skip_rate"]["value"] == .5
    assert stats["start_mae_sec"]["value"] == stats["end_mae_sec"]["value"] == 5
    assert stats["flag_accuracy"]["value"] == 1
    assert stats["mixed_false_positive"] == 1
    assert stats["degraded_rate"]["value"] == .5
    assert "all_accuracy" not in stats


def test_duplicate_media_not_counted_twice(tmp_path):
    (tmp_path / "part.flv").write_bytes(b"bad")
    sample = dict(id="a", group="g", video="part.flv", games=[])
    with pytest.raises(ValueError, match="duplicate"):
        evaluate([sample, dict(sample, id="b")], tmp_path)


def test_recorded_request_metrics_are_separate_from_offline_run(tmp_path):
    (tmp_path / "part.flv").write_bytes(b"bad")
    sample = dict(id="a", group="g", video="part.flv", games=[],
                  observed=dict(status="partial", reason="vlm_upstream_502", hud_rows=2,
                                sent_rows=1, call_error=True, read_bytes=1234, temp_bytes=99))
    report = evaluate([sample], tmp_path)
    run = report["observed"]["holdout"]
    assert run["statuses"] == {"partial": 1}
    assert run["call_rate"]["value"] == run["call_error_rate"]["value"] == 1
    assert run["sent_rate"]["value"] == .5 and run["usage_missing"] == 1
    assert run["read_bytes"]["p95"] == 1234
    assert report["groups"]["holdout/video/off"]["statuses"] == {"failed": 1}


def test_observed_counts_cannot_exceed_submitted_rows(tmp_path):
    (tmp_path / "bad.flv").write_bytes(b"bad")
    sample = dict(id="a", group="g", video="bad.flv", games=[],
                  observed=dict(status="skipped", hud_rows=1, sent_rows=1, call_error=False,
                                rejected_rows=2))
    with pytest.raises(ValueError):
        evaluate([sample], tmp_path)
