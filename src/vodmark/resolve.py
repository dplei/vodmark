"""Offline LoL resolution. Validate before claiming a part, reserve before sending JPEG."""

from __future__ import annotations

import base64
import math
import re
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from vodmark import icons
from vodmark.contract import (
    MAX_HUD_JPEG_BYTES,
    MAX_HUD_ROWS,
    MAX_TIMELINE_ITEMS,
    PAYLOAD_VERSION,
    VOD_CONTRACT_VERSION,
    parse_strict_json,
    validate_vod_reason,
    validate_vod_timeline,
    validate_vod_title,
)

MAX_REQUEST_BYTES = 768 * 1024
MAX_MODEL_BYTES = 256 * 1024
_TIMELINE_FIELDS = {"start_sec", "end_sec", "title", "continues_from_prev_part", "continues_to_next_part"}
_DIAGNOSTICS = {
    "partial", "adaptive", "partial_reasons", "planned_samples", "attempted_samples",
    "successful_samples", "effective_step_sec", "stage_timings", "elapsed_sec",
    "sparse_flv", "sparse_fallback_reason", "excluded_reasons", "failure_reason",
}


class RequestError(ValueError):
    """Safe reason and HTTP status for the center transport."""

    def __init__(self, reason="invalid_payload", status=200):
        super().__init__(reason)
        self.reason = reason
        self.status = status


@dataclass
class Material:
    part_id: str = field(repr=False)
    timeline: list[dict]
    indices: list[int]
    hud: Image.Image | None
    extractor_version: str
    status: str
    reason: str | None


def _require(condition):
    if not condition:
        raise RequestError()


def _fields(value, allowed):
    _require(isinstance(value, dict) and value.keys() <= allowed)


def _number(value):
    _require(type(value) in (int, float) and math.isfinite(value) and value >= 0)
    return value


def _identifier(value, limit):
    _require(isinstance(value, str) and 0 < len(value.strip()) <= limit)
    _require(value.isprintable())
    return value.strip()


def _read_hud(encoded, indices):
    _require(isinstance(indices, list) and len(indices) <= MAX_HUD_ROWS)
    _require(all(type(i) is int for i in indices) and len(set(indices)) == len(indices))
    if encoded is None:
        _require(not indices)
        return None
    _require(indices and isinstance(encoded, str))
    jpeg = base64.b64decode(encoded, validate=True)
    _require(len(jpeg) <= MAX_HUD_JPEG_BYTES and jpeg.startswith(b"\xff\xd8\xff"))
    _require(base64.b64encode(jpeg).decode() == encoded)
    hud = icons.decode_hud(jpeg, len(indices))
    hud.info.clear()
    return hud


def _validate_metadata(payload, count):
    # Never forward raw diagnostics, including user-provided strings, to the model.
    meta = payload.get("segment_meta", [])
    _require(isinstance(meta, list) and len(meta) <= count)
    seen = set()
    for row in meta:
        _fields(row, {"timeline_index", "detection_method", "confidence", "sample_count"})
        i = row["timeline_index"]
        _require(type(i) is int and 0 <= i < count and i not in seen)
        seen.add(i)
        _require(row["detection_method"] in ("clock_ocr", "hud_heuristic", "hud", "hud_fallback"))
        _require(_number(row["confidence"]) <= 1)
        _require(type(row["sample_count"]) is int and row["sample_count"] >= 0)
    diag = payload.get("diagnostics", {})
    _fields(diag, _DIAGNOSTICS)
    for key, value in diag.items():
        if key in ("partial", "adaptive", "sparse_flv"):
            _require(type(value) is bool)
        elif key in ("partial_reasons", "excluded_reasons"):
            _require(isinstance(value, list) and len(value) <= 16)
            _require(all(validate_vod_reason(code) for code in value))
        elif key in ("sparse_fallback_reason", "failure_reason"):
            validate_vod_reason(value)
        elif key == "stage_timings":
            _fields(value, {"probe", "coarse_scan", "frame_extraction", "ocr", "refinement", "hud"})
            for seconds in value.values():
                _number(seconds)
        else:
            _number(value)


def _v2(part_id, ext):
    _fields(ext, {"version", "status", "reason", "timeline", "payload"})
    _require(type(ext["version"]) is int and ext["version"] == VOD_CONTRACT_VERSION)
    status = ext["status"]
    reason = validate_vod_reason(ext.get("reason"))
    raw_timeline = ext.get("timeline", [])
    timeline = validate_vod_timeline(raw_timeline)
    for raw, item in zip(raw_timeline, timeline):
        _fields(raw, _TIMELINE_FIELDS)
        item["title"] = None
    payload = ext.get("payload")
    if status in ("failed", "skipped"):
        _require(reason and payload in (None, {}) and (status == "failed" or not timeline))
        return Material(part_id, timeline, [], None, "", status, reason)
    _require(status == "ready" and timeline)
    if payload is None or payload == {}:
        return Material(part_id, timeline, [], None, "", status, reason)
    _fields(payload, {"payload_version", "extractor_version", "profile", "duration_sec",
                      "hud_jpeg_base64", "hud_timeline_indices", "segment_meta", "diagnostics"})
    _require(type(payload["payload_version"]) is int and payload["payload_version"] == PAYLOAD_VERSION)
    _require(payload["profile"] == "lol" and _number(payload["duration_sec"]) > 0)
    version = validate_vod_reason(payload["extractor_version"])
    _require(version)
    _validate_metadata(payload, len(timeline))
    indices = payload.get("hud_timeline_indices", [])
    hud = _read_hud(payload.get("hud_jpeg_base64"), indices)
    _require(indices == sorted(indices) and all(0 <= i < len(timeline) for i in indices))
    return Material(part_id, timeline, indices, hud, version, status, reason)


def _legacy(part_id, ext):
    _fields(ext, _DIAGNOSTICS | {"schema_version", "game", "part_id", "duration_sec", "segments",
                                 "hud_strip_segment_indices", "hud_jpeg_base64", "skipped", "skip_reason"})
    _require(ext["schema_version"] == "1.0" and ext["game"] == "lol")
    _require(_identifier(ext.get("part_id", part_id), 256) == part_id)
    duration = _number(ext["duration_sec"])
    segments = ext["segments"]
    _require(isinstance(segments, list) and len(segments) <= MAX_TIMELINE_ITEMS)
    for seg in segments:
        _fields(seg, _TIMELINE_FIELDS | {"index", "champion", "champion_en", "sample_count",
                                         "confidence", "detection_method"})
        _require(type(seg["index"]) is int and 0 <= seg["index"] <= 0xffffffff)
        _number(seg["start_sec"])
    ordered = sorted(segments, key=lambda s: s["start_sec"])
    positions = {seg["index"]: i for i, seg in enumerate(ordered)}
    _require(len(positions) == len(ordered))
    timeline = validate_vod_timeline(ordered)
    for item in timeline:
        item["title"] = None
    ids = ext.get("hud_strip_segment_indices", [])
    hud = _read_hud(ext.get("hud_jpeg_base64"), ids)
    # Legacy JPEG order is independent of the order of segments.
    indices = [positions[i] for i in ids]
    skipped = ext.get("skipped", False)
    _require(type(skipped) is bool and not (skipped and timeline))
    status, reason = "ready", None
    if not timeline:
        if duration == 0:
            status, reason = "failed", "duration_probe_failed"
        elif ext.get("partial") or ext.get("failure_reason"):
            status, reason = "failed", "insufficient_coverage"
        else:
            status, reason = "skipped", "no_matches_detected"
            if skipped and str(ext.get("skip_reason")).startswith("duration_below_threshold"):
                reason = "duration_below_threshold"
    return Material(part_id, timeline, indices, hud, "1.0", status, reason)


def parse_request(raw: bytes) -> Material:
    """Return only validated material. No local path, URL or model options survive."""
    if len(raw) > MAX_REQUEST_BYTES:
        raise RequestError("payload_too_large", 413)
    try:
        obj = parse_strict_json(raw)
    except ValueError:
        raise RequestError("invalid_json", 400) from None
    try:
        _fields(obj, {"part_id", "profile", "duration_sec", "extraction"})
        part_id = _identifier(obj["part_id"], 256)
        if _identifier(obj["profile"], 64) != "lol":
            raise RequestError("unsupported_profile")
        _number(obj["duration_sec"])
        ext = obj["extraction"]
        _require(isinstance(ext, dict))
        return _v2(part_id, ext) if "version" in ext else _legacy(part_id, ext)
    except RequestError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError, OSError, Image.DecompressionBombError):
        raise RequestError() from None


def _parse_games(text: str, count: int) -> dict[int, dict]:
    if not isinstance(text, str) or len(text.encode()) > MAX_MODEL_BYTES:
        raise ValueError("invalid model content")
    text = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", text, re.S | re.I)
    obj = parse_strict_json((fence[1] if fence else text).encode())
    if not isinstance(obj, dict) or not isinstance(obj.get("games"), list):
        raise ValueError("expected games")
    rows = {}
    for game in obj["games"]:
        if not isinstance(game, dict):
            continue
        i = game.get("index")
        if type(i) is int and 1 <= i <= count:
            # Once a row is ambiguous no later duplicate can restore it.
            rows[i] = game if i not in rows else {}
    return rows


def _response(status, timeline, reason=None):
    result = dict(version=VOD_CONTRACT_VERSION, status=status,
                  timeline=validate_vod_timeline([] if status == "failed" else timeline))
    if reason:
        result["reason"] = validate_vod_reason(reason)
    return result


@dataclass
class Resolution:
    material: Material
    resolver: Resolver
    timeline: list[dict]
    candidates: list[list[dict]] = field(default_factory=list)
    remaining: list[int] = field(default_factory=list)
    jpeg: bytes | None = field(default=None, repr=False)
    decisions: dict[int, str] = field(default_factory=dict)

    def finish(self, content: str | None = None, *, error: str | None = None) -> dict:
        """Fuse a single model outcome without mutating the icon-only checkpoint."""
        self.decisions.clear()
        mat = self.material
        if mat.status != "ready":
            return _response(mat.status, mat.timeline, mat.reason)
        if mat.hud is None:
            return _response("skipped", mat.timeline, "no_hud_image")

        timeline = [dict(item) for item in self.timeline]
        if self.remaining:
            if error is None and content is None:
                error = "vlm_not_configured"
            if error is None:
                try:
                    games = _parse_games(content, len(self.remaining))
                except ValueError:
                    error = "vlm_invalid_response"
                else:
                    for pos, idx in enumerate(self.remaining, 1):
                        name, decision = self.resolver.validate_game(games.get(pos, {}))
                        self.decisions[idx] = decision
                        timeline[idx]["title"] = name
                    if any(code.startswith("vlm_") for code in self.decisions.values()):
                        error = "vlm_validation_rejected"
        else:
            error = None

        hits = sum(item["title"] is not None for item in timeline)
        if hits == len(timeline):
            return _response("completed", timeline)
        if error:
            return _response("partial" if hits else "failed", timeline, error)
        reason = "non_lol_rejected" if "non_lol_rejected" in self.decisions.values() else "partial_hud_missing"
        return _response("partial" if hits else "skipped", timeline, reason)


class Resolver:
    """One trusted, versioned dictionary shared across independent requests."""

    def __init__(self, index: icons.Index):
        n = len(index.ids)
        if (not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", index.version)
                or len(index.names) != n or index.icons.shape != (n, 4, 8, 8, 3)
                or index.icons.dtype != np.uint8 or not index.icons.any(axis=(2, 3, 4)).all()):
            raise ValueError("invalid icon index")
        self.names = {}
        self.ids = {}
        for hero, name in zip(index.ids, index.names):
            hero = validate_vod_title(hero)
            name = validate_vod_title(name)
            if not hero or not hero.isascii() or not hero.isalnum() or not name:
                raise ValueError("invalid champion")
            key = hero.lower()
            if key in self.names or name in self.ids:
                raise ValueError("ambiguous champion")
            self.names[key] = name
            self.ids[name] = key
        if self.names.get("jayce") != "杰斯" or self.names.get("sylas") != "塞拉斯":
            raise ValueError("unexpected zh_CN dictionary")
        self.index = index

    def validate_game(self, game):
        if game.get("is_lol") is False:
            return None, "non_lol_rejected"
        if game.get("is_lol") is not True:
            return None, "vlm_invalid_row"
        try:
            hero = validate_vod_title(game.get("champion_en"))
            name = validate_vod_title(game.get("champion_zh"))
        except ValueError:
            return None, "vlm_invalid_row"
        if not hero or not hero.isascii() or hero.lower() not in self.names:
            return None, "vlm_unknown_id"
        if name not in self.ids:
            return None, "vlm_zh_untrusted"
        if self.ids[name] != hero.lower():
            return None, "vlm_name_mismatch"
        return self.names[hero.lower()], "accepted"

    def prepare(self, material: Material) -> Resolution:
        plan = Resolution(material, self, [dict(item) for item in material.timeline])
        if material.hud is None:
            return plan
        matches = icons.identify_hud(self.index, material.hud, len(material.indices),
                                     include_all_misses=True)
        plan.candidates = matches["rows"]
        for hit in matches["games"]:
            idx = material.indices[hit["index"] - 1]
            plan.timeline[idx]["title"] = self.names[hit["champion_en"].strip().lower()]
        plan.remaining = [material.indices[i - 1] for i in matches["remaining"]]
        if plan.remaining:
            plan.jpeg = base64.b64decode(matches["fallback"])
        return plan
