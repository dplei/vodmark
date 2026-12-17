"""VodMark v2 cross-project HTTP/JSON contract validation and response builders."""

from __future__ import annotations

import base64
import io
import json
import math
import re
import unicodedata
from typing import Any

from PIL import Image

from vodmark.lol_policy import ProfilePolicy
from vodmark.models import AnalysisResult, GameSegment

VOD_CONTRACT_VERSION = 2
PAYLOAD_VERSION = 1

MAX_TIMELINE_ITEMS = 128
MAX_TITLE_CHARS = 64
MAX_REASON_CHARS = 64
MAX_HUD_ROWS = 12
MAX_HUD_JPEG_BYTES = 512 * 1024
MAX_V2_RESPONSE_BYTES = 700 * 1024

_MAX_JSON_DEPTH = 16
_REASON_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}\Z")
_ALLOWED_DETECTION_METHODS = frozenset({"clock_ocr", "hud_heuristic", "hud_fallback", "hud"})
_ALLOWED_STAGE_TIMING_KEYS = frozenset(
    {"probe", "coarse_scan", "frame_extraction", "ocr", "refinement", "hud"}
)
_MAX_DIAGNOSTIC_REASONS = 16
_DEGRADE_LADDER: tuple[tuple[int, int], ...] = (
    (960, 75),
    (720, 65),
    (600, 55),
    (480, 45),
)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError("Duplicate JSON key.")
        obj[k] = v
    return obj


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError("Non-finite JSON constant not allowed.")


def _check_json_depth(obj: Any, depth: int = 0) -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError("Non-finite JSON number.")
    if depth > _MAX_JSON_DEPTH:
        raise ValueError("JSON nesting depth exceeded.")
    if isinstance(obj, dict):
        for v in obj.values():
            _check_json_depth(v, depth + 1)
    elif isinstance(obj, list):
        for v in obj:
            _check_json_depth(v, depth + 1)


def parse_strict_json(raw_body: bytes) -> Any:
    text = raw_body.decode("utf-8")
    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_finite_constant,
        )
    except RecursionError:
        raise ValueError("JSON nesting depth exceeded.") from None
    _check_json_depth(parsed)
    return parsed


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def validate_vod_reason(raw: str | None) -> str | None:
    """Validate machine-readable reason code (1-64 ASCII [A-Za-z0-9_.:-])."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError("reason must be a string or None")
    if not raw or len(raw) > MAX_REASON_CHARS:
        raise ValueError("invalid reason length")
    if not _REASON_RE.match(raw):
        raise ValueError("reason must be a machine-readable code")
    return raw


def validate_vod_title(raw: str | None) -> str | None:
    """Validate optional single-line timeline title (<= 64 chars, no control chars)."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError("timeline title must be a string or None")
    for ch in raw:
        if ch in ("\u2028", "\u2029") or unicodedata.category(ch).startswith("C"):
            raise ValueError("timeline title must not contain control characters")
    trimmed = raw.strip()
    if not trimmed:
        return None
    if len(trimmed) > MAX_TITLE_CHARS:
        raise ValueError(f"timeline title exceeds {MAX_TITLE_CHARS} characters")
    return trimmed


def validate_vod_timeline(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate and normalize v2 VodTimelineItem list (<= 128, sorted, 0 <= start < end)."""
    if not isinstance(items, list):
        raise ValueError("timeline must be a list")
    if len(items) > MAX_TIMELINE_ITEMS:
        raise ValueError(f"timeline length {len(items)} exceeds limit {MAX_TIMELINE_ITEMS}")

    normalized: list[dict[str, Any]] = []
    prev_start: float | None = None
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"timeline item {idx} must be an object")
        start_raw = item.get("start_sec")
        end_raw = item.get("end_sec")
        if not _is_finite_number(start_raw) or not _is_finite_number(end_raw):
            raise ValueError(f"invalid time range on timeline item {idx}")
        start_sec = float(start_raw)
        end_sec = float(end_raw)
        if start_sec < 0.0 or start_sec >= end_sec:
            raise ValueError(f"invalid time range on timeline item {idx}")
        if prev_start is not None and start_sec < prev_start:
            raise ValueError("timeline items must be sorted by start_sec")
        prev_start = start_sec

        title = validate_vod_title(item.get("title"))
        c_prev = item.get("continues_from_prev_part", False)
        c_next = item.get("continues_to_next_part", False)
        if not isinstance(c_prev, bool) or not isinstance(c_next, bool):
            raise ValueError(f"invalid continuation flag on timeline item {idx}")

        normalized.append(
            {
                "start_sec": start_sec,
                "end_sec": end_sec,
                "title": title,
                "continues_from_prev_part": c_prev,
                "continues_to_next_part": c_next,
            }
        )
    return normalized


def make_v2_extraction_response(
    status: str,
    *,
    reason: str | None = None,
    timeline: list[dict[str, Any]] | None = None,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a contract-validated VodExtraction (version 2) dict."""
    if status not in ("ready", "skipped", "failed"):
        raise ValueError(f"invalid extraction status: {status!r}")
    checked_reason = validate_vod_reason(reason)
    checked_timeline = validate_vod_timeline(timeline if timeline is not None else [])
    if status == "ready" and not checked_timeline:
        raise ValueError("ready extraction must have non-empty timeline")
    if status in ("skipped", "failed") and checked_reason is None:
        raise ValueError(f"{status} extraction must include a reason")

    body: dict[str, Any] = {
        "version": VOD_CONTRACT_VERSION,
        "status": status,
    }
    if checked_reason is not None:
        body["reason"] = checked_reason
    body["timeline"] = checked_timeline
    if payload is not None:
        body["payload"] = payload
    return body


def _sanitize_code_list(values: list[str]) -> list[str]:
    out: list[str] = []
    for raw in values:
        if len(out) >= _MAX_DIAGNOSTIC_REASONS:
            break
        if isinstance(raw, str) and _REASON_RE.match(raw) and raw not in out:
            out.append(raw)
    return out


def _sanitize_diagnostics(result: AnalysisResult) -> dict[str, Any]:
    stage_timings: dict[str, float] = {}
    for k, v in (result.stage_timings or {}).items():
        if k in _ALLOWED_STAGE_TIMING_KEYS and _is_finite_number(v) and float(v) >= 0.0:
            stage_timings[k] = round(float(v), 3)

    sparse_reason: str | None = None
    if isinstance(result.sparse_fallback_reason, str) and _REASON_RE.match(result.sparse_fallback_reason):
        sparse_reason = result.sparse_fallback_reason

    elapsed = round(float(result.elapsed_sec), 3) if _is_finite_number(result.elapsed_sec) else 0.0
    return {
        "partial": bool(result.partial),
        "adaptive": bool(result.adaptive),
        "partial_reasons": _sanitize_code_list(list(result.partial_reasons)),
        "planned_samples": max(0, int(result.planned_samples)),
        "attempted_samples": max(0, int(result.attempted_samples)),
        "successful_samples": max(0, int(result.successful_samples)),
        "effective_step_sec": max(0, int(result.effective_step_sec)),
        "elapsed_sec": max(0.0, elapsed),
        "stage_timings": stage_timings,
        "sparse_flv": bool(result.sparse_flv),
        "sparse_fallback_reason": sparse_reason,
        "excluded_reasons": _sanitize_code_list(list(result.excluded_reasons)),
    }


def _crop_hud_rows(
    hud_jpeg_bytes: bytes,
    total_rows: int,
    keep_positions: list[int],
) -> bytes | None:
    """Keep only selected 0-based row positions from a uniform-height stacked HUD JPEG."""
    if not keep_positions or total_rows <= 0:
        return None
    if keep_positions == list(range(total_rows)):
        return hud_jpeg_bytes
    try:
        with Image.open(io.BytesIO(hud_jpeg_bytes), formats=["JPEG"]) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            if w <= 0 or h < total_rows:
                return None
            row_h = h // total_rows
            if row_h <= 0:
                return None
            out = Image.new("RGB", (w, row_h * len(keep_positions)))
            for dst_idx, src_pos in enumerate(keep_positions):
                top = src_pos * row_h
                strip = rgb.crop((0, top, w, top + row_h))
                out.paste(strip, (0, dst_idx * row_h))
            buf = io.BytesIO()
            out.save(buf, format="JPEG", quality=90, optimize=True)
            return buf.getvalue()
    except Exception:
        return None


def _recompress_hud_jpeg(hud_jpeg_bytes: bytes, *, target_width: int, quality: int) -> bytes | None:
    try:
        with Image.open(io.BytesIO(hud_jpeg_bytes), formats=["JPEG"]) as img:
            rgb = img.convert("RGB")
            if rgb.width > target_width:
                scale = target_width / rgb.width
                new_h = max(1, int(round(rgb.height * scale)))
                rgb = rgb.resize((target_width, new_h), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=quality, optimize=True)
            return buf.getvalue()
    except Exception:
        return None


def encode_v2_json(body: dict[str, Any]) -> bytes:
    """Canonical UTF-8 JSON encoding shared by v2 response size guard and HTTP transport."""
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _serialized_size(body: dict[str, Any]) -> int:
    return len(encode_v2_json(body))


def _map_skip_reason(raw: str | None) -> str:
    if isinstance(raw, str):
        if raw.startswith("duration_below_threshold"):
            return "duration_below_threshold"
        if _REASON_RE.match(raw):
            return raw
    return "no_matches_detected"


def build_v2_extraction_response(
    result: AnalysisResult,
    *,
    policy: ProfilePolicy,
    hud_jpeg_bytes: bytes | None,
    max_response_bytes: int = MAX_V2_RESPONSE_BYTES,
    max_hud_jpeg_bytes: int = MAX_HUD_JPEG_BYTES,
) -> dict[str, Any]:
    """Convert an AnalysisResult + optional HUD JPEG into a contract-compliant v2 response."""
    if result.skipped:
        return make_v2_extraction_response(
            "skipped",
            reason=_map_skip_reason(result.skip_reason),
            timeline=[],
        )

    raw_segments = list(result.segments or [])
    if not raw_segments:
        if isinstance(result.failure_reason, str) and _REASON_RE.match(result.failure_reason):
            return make_v2_extraction_response("failed", reason=result.failure_reason, timeline=[])
        if "coarse_circuit_breaker" in result.partial_reasons:
            return make_v2_extraction_response("failed", reason="coarse_circuit_breaker", timeline=[])
        if result.partial:
            return make_v2_extraction_response("failed", reason="extract_budget_exhausted", timeline=[])
        return make_v2_extraction_response("skipped", reason="no_matches_detected", timeline=[])

    # Drop degenerate intervals without fabricating time; sort by start_sec.
    valid_segments: list[GameSegment] = []
    for seg in raw_segments:
        if (
            _is_finite_number(seg.start_sec)
            and _is_finite_number(seg.end_sec)
            and float(seg.start_sec) >= 0.0
            and float(seg.start_sec) < float(seg.end_sec)
        ):
            valid_segments.append(seg)

    valid_segments.sort(key=lambda s: (float(s.start_sec), int(s.index)))

    if not valid_segments or len(valid_segments) > MAX_TIMELINE_ITEMS:
        return make_v2_extraction_response("failed", reason="invalid_timeline", timeline=[])

    old_index_to_timeline_idx: dict[int, int] = {}
    timeline: list[dict[str, Any]] = []
    segment_meta: list[dict[str, Any]] = []
    for tl_idx, seg in enumerate(valid_segments):
        old_index_to_timeline_idx[int(seg.index)] = tl_idx
        timeline.append(
            {
                "start_sec": float(seg.start_sec),
                "end_sec": float(seg.end_sec),
                "title": None,
                "continues_from_prev_part": bool(seg.continues_from_prev_part),
                "continues_to_next_part": bool(seg.continues_to_next_part),
            }
        )
        method = seg.detection_method if seg.detection_method in _ALLOWED_DETECTION_METHODS else "clock_ocr"
        conf = float(seg.confidence) if _is_finite_number(seg.confidence) else 1.0
        conf = max(0.0, min(1.0, round(conf, 4)))
        segment_meta.append(
            {
                "timeline_index": tl_idx,
                "detection_method": method,
                "confidence": conf,
                "sample_count": max(0, int(seg.sample_count)),
            }
        )

    # Rebuild 0-based hud_timeline_indices and crop HUD rows if any segment was dropped/reordered.
    raw_strip_indices = list(result.hud_strip_segment_indices or [])
    orig_row_count = len(raw_strip_indices)
    mapped_pairs: list[tuple[int, int]] = []  # (new_timeline_idx, orig_row_pos)
    seen_tl: set[int] = set()
    for row_pos, seg_idx in enumerate(raw_strip_indices):
        tl_idx = old_index_to_timeline_idx.get(int(seg_idx))
        if tl_idx is None or tl_idx in seen_tl:
            continue
        seen_tl.add(tl_idx)
        mapped_pairs.append((tl_idx, row_pos))

    mapped_pairs.sort(key=lambda pair: pair[0])
    mapped_pairs = mapped_pairs[:MAX_HUD_ROWS]

    hud_bytes: bytes | None = None
    hud_timeline_indices: list[int] = []
    if hud_jpeg_bytes and mapped_pairs and orig_row_count > 0:
        keep_positions = [row_pos for _, row_pos in mapped_pairs]
        cropped = _crop_hud_rows(hud_jpeg_bytes, orig_row_count, keep_positions)
        if cropped:
            hud_bytes = cropped
            hud_timeline_indices = [tl_idx for tl_idx, _ in mapped_pairs]

    reason = "partial_budget_degraded" if result.partial else None
    duration_val = max(0, int(result.duration_sec)) if _is_finite_number(result.duration_sec) else 0

    payload: dict[str, Any] = {
        "payload_version": PAYLOAD_VERSION,
        "extractor_version": policy.extractor_version,
        "profile": policy.profile,
        "duration_sec": duration_val,
        "hud_jpeg_base64": base64.b64encode(hud_bytes).decode("ascii") if hud_bytes else None,
        "hud_timeline_indices": list(hud_timeline_indices),
        "segment_meta": segment_meta,
        "diagnostics": _sanitize_diagnostics(result),
    }

    resp = make_v2_extraction_response(
        "ready",
        reason=reason,
        timeline=timeline,
        payload=payload,
    )

    def _fits(current_resp: dict[str, Any], current_jpeg: bytes | None) -> bool:
        if current_jpeg is not None and len(current_jpeg) > max_hud_jpeg_bytes:
            return False
        return _serialized_size(current_resp) <= max_response_bytes

    if _fits(resp, hud_bytes):
        return resp

    # Step 1: progressive JPEG re-compression down to floor (width 480px, quality 45).
    if hud_bytes is not None:
        for width, quality in _DEGRADE_LADDER:
            smaller = _recompress_hud_jpeg(hud_bytes, target_width=width, quality=quality)
            if smaller is None:
                break
            hud_bytes = smaller
            payload["hud_jpeg_base64"] = base64.b64encode(hud_bytes).decode("ascii")
            if _fits(resp, hud_bytes):
                return resp

    # Step 2: strip diagnostics and segment_meta, re-check both JPEG and response limits.
    payload.pop("diagnostics", None)
    payload.pop("segment_meta", None)
    if _fits(resp, hud_bytes):
        return resp

    # Step 3: drop HUD image entirely to preserve base timeline within budget.
    hud_bytes = None
    payload["hud_jpeg_base64"] = None
    payload["hud_timeline_indices"] = []
    if _fits(resp, hud_bytes):
        return resp

    return make_v2_extraction_response("failed", reason="internal_error", timeline=[])
