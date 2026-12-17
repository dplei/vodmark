import base64
import io
import json

import numpy as np
import pytest
from PIL import Image

from vodmark import contract, icons
from vodmark.lol_policy import get_profile_policy
from vodmark.models import AnalysisResult, GameSegment


def test_reason_rejects_trailing_newline():
    with pytest.raises(ValueError):
        contract.validate_vod_reason("valid\n")


def test_node_preserves_hud_detection_method():
    result = AnalysisResult("test", "local", duration_sec=800, segments=[
        GameSegment(index=1, start_sec=20, end_sec=600, detection_method="hud_heuristic")
    ])
    body = contract.build_v2_extraction_response(result, policy=get_profile_policy("lol"), hud_jpeg_bytes=None)
    assert body["payload"]["segment_meta"][0]["detection_method"] == "hud_heuristic"


@pytest.fixture
def index():
    pixels = np.random.default_rng(42).integers(0, 255, (3, 4, 8, 8, 3), dtype=np.uint8)
    return icons.Index("15.1.1", ["Sylas", "Jayce", "Jax"], ["塞拉斯", "杰斯", "贾克斯"], pixels)


def image(index, rows):
    hud = Image.new("RGB", (800, 200 * len(rows)))
    for pos, hero in enumerate(rows):
        if hero is not None:
            for i, tile in enumerate(index.icons[hero]):
                hud.paste(Image.fromarray(tile).resize((40, 40)), (320 + i * 50, 110 + pos * 200))
    buf = io.BytesIO()
    hud.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue() + b"PRIVATE").decode()


def request(index, rows=(0, None)):
    return dict(part_id=" p1 ", profile="lol", duration_sec=0, extraction=dict(
        version=2, status="ready",
        timeline=[dict(start_sec=i * 100, end_sec=i * 100 + 95, title="fake",
                       continues_from_prev_part=i == 0) for i in range(len(rows))],
        payload=dict(payload_version=1, profile="lol", extractor_version="lol-1",
                     duration_sec=800, hud_jpeg_base64=image(index, rows),
                     hud_timeline_indices=list(range(len(rows))))))


def prepare(index, req):
    from vodmark.resolve import Resolver, parse_request
    return Resolver(index).prepare(parse_request(json.dumps(req).encode()))


def test_real_matching_and_fallback(index):
    plan = prepare(index, request(index))
    assert plan.remaining == [1]
    assert len(plan.candidates[0][0]["slots"]) == 4
    assert Image.open(io.BytesIO(plan.jpeg)).size == (800, 200)
    assert b"PRIVATE" not in plan.jpeg
    answer = plan.finish(error="vlm_upstream_502")
    assert (answer["status"], answer["reason"]) == ("partial", "vlm_upstream_502")
    assert [item["title"] for item in answer["timeline"]] == ["塞拉斯", None]
    assert answer["timeline"][0]["continues_from_prev_part"]
    assert prepare(index, request(index, (0,))).jpeg is None


def test_thresholds():
    slots = np.array([0.68, 0.68, 0.68, 0.3])
    assert icons.accepts_match(0.78, 0.66, slots)
    assert not icons.accepts_match(0.69, 0.2, slots)
    assert not icons.accepts_match(0.78, 0.661, slots)
    assert not icons.accepts_match(0.91, 0.2, np.array([1., 1., .679, .2]))


def model(*games):
    return json.dumps({"games": games})


def row(i=1, hero="Jayce", name="杰斯"):
    return dict(index=i, champion_en=hero, champion_zh=name, is_lol=True)


def test_mixed_identity_validation(index):
    plan = prepare(index, request(index))
    for game, code in [
        (row(hero="Sylas", name="苦难同行者"), "vlm_zh_untrusted"),
        (row(hero="Sylas"), "vlm_name_mismatch"),
        (row(hero="unknown"), "vlm_unknown_id"),
        (row(name="杰斯\n"), "vlm_invalid_row"),
        (row(name="杰斯" * 33), "vlm_invalid_row"),
        (row(name="杰斯哥"), "vlm_zh_untrusted"),
        (dict(row(), is_lol="false"), "vlm_invalid_row"),
        (dict(row(), is_lol=1), "vlm_invalid_row"),
        (row(True), "vlm_invalid_row"),
        (row(1.0), "vlm_invalid_row"),
        (row(2), "vlm_invalid_row"),
    ]:
        answer = plan.finish(model(game))
        assert plan.decisions == {1: code}
        assert (answer["status"], answer["reason"]) == ("partial", "vlm_validation_rejected")
        assert [s["title"] for s in answer["timeline"]] == ["塞拉斯", None]
    assert plan.finish(model(row(), row(), row()))["status"] == "partial"
    assert plan.finish(model(dict(index=1, is_lol=False)))["reason"] == "non_lol_rejected"
    for invalid in ["text " + model(row()), model(row()) + " extra", "x" * 262145,
                    '{"games":[],"games":[]}', "[]", '{"games":[NaN]}', '{"games":[1e999]}']:
        assert plan.finish(invalid)["reason"] == "vlm_invalid_response"
    good = plan.finish("```json\n" + model(row(hero="  jAyCE ", name=" 杰斯 ")) + "\n```")
    assert good["status"] == "completed" and "reason" not in good
    assert [s["title"] for s in good["timeline"]] == ["塞拉斯", "杰斯"]
    assert plan.finish()["timeline"][1]["title"] is None


def test_all_misses_and_row_local_errors(index):
    plan = prepare(index, request(index, (None, None)))
    assert plan.remaining == [0, 1] and b"PRIVATE" not in plan.jpeg
    assert Image.open(io.BytesIO(plan.jpeg)).size == (800, 400)
    for error in ("vlm_upstream_502", "vlm_timeout", "vlm_quota_exceeded", "vlm_outcome_unknown"):
        assert plan.finish(error=error) == dict(version=2, status="failed", reason=error, timeline=[])
    assert plan.finish()["reason"] == "vlm_not_configured"
    result = plan.finish(model(dict(index=1, is_lol=False), dict(index=2, is_lol=False)))
    assert result["status"] == "skipped" and len(result["timeline"]) == 2
    result = plan.finish(model(row(), row(), row(2, "sylas", "塞拉斯"), row(3)))
    assert result["status"] == "partial"
    assert [s["title"] for s in result["timeline"]] == [None, "塞拉斯"]
    assert plan.finish(model(row()))["reason"] == "vlm_validation_rejected"


def test_non_contiguous_v2_indices(index):
    req = request(index, (0, None, 1))
    ext = req["extraction"]
    ext["timeline"].insert(2, dict(start_sec=196, end_sec=199))
    ext["payload"]["hud_timeline_indices"] = [0, 1, 3]
    plan = prepare(index, req)
    assert plan.remaining == [1]
    answer = plan.finish(model(row(hero="jax", name="贾克斯")))
    assert answer["reason"] == "partial_hud_missing"
    assert [s["title"] for s in answer["timeline"]] == ["塞拉斯", "贾克斯", None, "杰斯"]


def test_generated_node_material_roundtrip(index):
    result = AnalysisResult("test", "local", duration_sec=800,
                            segments=[GameSegment(1, 10, 600)], hud_strip_segment_indices=[1])
    req = request(index)
    req["extraction"] = contract.build_v2_extraction_response(
        result, policy=get_profile_policy("lol"), hud_jpeg_bytes=base64.b64decode(image(index, [0])))
    plan = prepare(index, req)
    assert plan.material.part_id == "p1"
    assert plan.jpeg is None and not plan.remaining
    assert plan.finish()["status"] == "completed"


def legacy(index):
    return dict(schema_version="1.0", game="lol", duration_sec=0, segments=[
        dict(index=42, start_sec=110, end_sec=250, champion="假", champion_en="Jax"),
        dict(index=0, start_sec=0, end_sec=95, continues_from_prev_part=True),
    ], hud_jpeg_base64=image(index, (0, None)), hud_strip_segment_indices=[42, 0])


@pytest.mark.parametrize("agent", [True, False])
def test_legacy_unsorted_zero_duration(index, agent):
    req = request(index)
    ext = req["extraction"] = legacy(index)
    if agent:
        ext["part_id"] = "p1"
    else:
        ext.update(AnalysisResult("test", "local", 0).diagnostics(), skipped=False, skip_reason=None)
    plan = prepare(index, req)
    assert plan.remaining == [0]
    result = plan.finish(model(row()))
    assert [s["title"] for s in result["timeline"]] == ["杰斯", "塞拉斯"]
    assert result["timeline"][0]["continues_from_prev_part"]


def test_no_material_and_terminal_states(index):
    req = request(index)
    ext = req["extraction"]
    for empty in ({}, None):
        ext["payload"] = empty
        plan = prepare(index, req)
        assert plan.jpeg is None and plan.finish()["reason"] == "no_hud_image"
        assert all(s["title"] is None for s in plan.finish()["timeline"])
    for status, reason in [("failed", "duration_probe_failed"), ("skipped", "no_matches_detected")]:
        req["extraction"] = dict(version=2, status=status, reason=reason, timeline=[])
        assert prepare(index, req).finish() == req["extraction"]
    old = req["extraction"] = dict(game="lol", schema_version="1.0", duration_sec=0,
                                    segments=[], skipped=True, skip_reason="duration_below_threshold (0s < 600s)")
    assert prepare(index, req).finish()["status"] == "failed"
    old["duration_sec"] = 40
    assert prepare(index, req).finish()["reason"] == "duration_below_threshold"


def test_reject_ambiguous_or_broken_indices(index, tmp_path):
    from vodmark.resolve import Resolver
    path = tmp_path / "lol.npz"
    np.savez(path, **vars(index))
    Resolver(icons.load(path))
    for change in [dict(names=["解脱者", "未来守护者", "武器大师"]),
                   dict(names=["塞拉斯", "杰斯", " 杰斯 "]), dict(ids=["Sylas", "Jayce", "JAYCE"]),
                   dict(version="latest"), dict(icons=index.icons[:, :3]), dict(names=["", "杰斯", "贾克斯"])]:
        with pytest.raises(ValueError):
            Resolver(icons.Index(**(vars(index) | change)))


def test_request_guards(index):
    from vodmark.resolve import RequestError, parse_request
    for raw, code in [(b"x" * (768 * 1024 + 1), 413), (b"\xff", 400),
                      (b'{"k":1,"k":1}', 400), (b'{"x":1e999}', 400),
                      (b"[" * 25 + b"]" * 25, 400)]:
        with pytest.raises(RequestError) as err:
            parse_request(raw)
        assert err.value.status == code
    req = request(index)
    ext = req["extraction"]
    payload = ext["payload"]
    old = legacy(index)
    invalid = [req | change for change in [
        dict(part_id=" "), dict(duration_sec=True), dict(duration_sec=-1), dict(duration_sec=10**400),
        dict(profile="music"), dict(extraction=ext | {"version": 3}),
        dict(extraction=ext | {"schema_version": "1.0"}), dict(extraction=ext | {"timeline": []}),
        dict(extraction=ext | {"timeline": ext["timeline"][::-1]}),
    ]]
    for change in [dict(game="music"), dict(part_id="other"), dict(hud_strip_segment_indices=[]),
                   dict(segments=old["segments"] * 2), dict(hud_strip_segment_indices=[42, 1])]:
        invalid.append(req | dict(extraction=old | change))
    for change in [
        dict(payload_version=True), dict(payload_version=2), dict(profile="other"),
        dict(hud_timeline_indices=[False, 1]), dict(hud_timeline_indices=[1, 0]),
        dict(hud_timeline_indices=[0, 0]), dict(hud_timeline_indices=[0, 2]),
        dict(hud_timeline_indices=[]), dict(hud_jpeg_base64=None), dict(hud_jpeg_base64="!!!"),
        dict(hud_jpeg_base64=base64.b64encode(b"\xff\xd8\xffbad").decode()),
        dict(hud_jpeg_base64=base64.b64encode(b"\xff\xd8\xff"+bytes(524288)).decode()),
        dict(diagnostics={"stage_timings":{"ocr": True}}), dict(segment_meta=[{}]),
        dict(model="x"), dict(base_url="http://127.0.0.1"), dict(prompt="override"), dict(path="/tmp/test"),
    ]:
        invalid.append(req | dict(extraction=ext | dict(payload=payload | change)))
    for bad in invalid:
        with pytest.raises(RequestError) as err:
            parse_request(json.dumps(bad).encode())
        assert err.value.reason == ("unsupported_profile" if bad["profile"] == "music" else "invalid_payload")


@pytest.mark.parametrize("size", [(2049, 600), (800, 80), (800, 1100), (4, 1)])
def test_image_geometry_rejected_before_matching(index, size):
    from vodmark.resolve import RequestError, parse_request
    buf = io.BytesIO()
    Image.new("RGB", size).save(buf, "JPEG")
    req = request(index)
    req["extraction"]["payload"]["hud_jpeg_base64"] = base64.b64encode(buf.getvalue()).decode()
    with pytest.raises(RequestError):
        parse_request(json.dumps(req).encode())


def test_all_miss_v1_compatibility_and_clean_sample(index):
    buf = io.BytesIO()
    Image.new("RGB", (800, 200)).save(buf, "JPEG", exif=b"Exif\0\0PRIVATE")
    legacy_result = icons.identify(index, buf.getvalue(), 1)
    assert legacy_result["remaining"] == [1] and "fallback" not in legacy_result
    req = request(index, (None,))
    req["extraction"]["payload"]["hud_jpeg_base64"] = base64.b64encode(buf.getvalue()).decode()
    plan = prepare(index, req)
    assert b"PRIVATE" not in plan.jpeg
    assert "exif" not in plan.material.hud.info


def test_v2_terminal_default_empty_timeline(index):
    req = request(index)
    req["extraction"] = dict(version=2, status="failed", reason="duration_probe_failed")
    assert prepare(index, req).finish() == dict(req["extraction"], timeline=[])
