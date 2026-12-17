"""Bounded random access and duration scanning for live FLV recordings."""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from vodmark.models import ExtractionCancelledError

_MIN_SIZE = 512 * 1024**2
_WINDOW = 8 * 1024 * 1024
_HEADER = b"FLV\x01\x01\x00\x00\x00\x09\x00\x00\x00\x00"
_MAX_BACKWARD_TAGS = 8
_MAX_SPAN_SEC = 7 * 86400.0
_MAX_TRACK_SKEW_MS = 60_000
_MAX_DTS_BACKWARD_MS = 5000
_TAG_HEADER_RE = re.compile(rb"[\x08\x09\x12].{7}\x00\x00\x00", re.DOTALL)
_TAIL_SEARCH_SLICES = (256 * 1024, 1024 * 1024, _WINDOW)


class _ParsedTag(NamedTuple):
    offset: int
    end: int
    tag_type: int
    ts_ms: int
    is_media: bool


@dataclass(frozen=True)
class FLVTimingScan:
    """Result of bounded head/tail FLV timestamp scanning."""

    is_flv: bool
    span_sec: float | None = None
    first_ts_ms: int | None = None
    last_ts_ms: int | None = None
    track: int | None = None
    anomaly: str | None = None
    file_size: int | None = None
    full_coverage: bool = True
    ref_bytes_per_ms: float | None = None
    media_span_sec: float | None = None
    media_first_ts_ms: int | None = None
    media_last_ts_ms: int | None = None


def _check_scan_control(
    cancel_event: threading.Event | None,
    deadline: float | None,
) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ExtractionCancelledError("FLV duration scan cancelled.")
    if deadline is not None and time.monotonic() >= deadline:
        raise RuntimeError("FLV duration scan timed out.")


def _is_media_payload(tag_type: int, data: bytes, payload_start: int, data_size: int) -> bool:
    if tag_type not in (8, 9) or data_size <= 0:
        return False
    first_byte = data[payload_start]
    if tag_type == 9:
        # Enhanced RTMP ExVideoTagHeader (bit 7 set): packet_type 0=SequenceStart, 2=SequenceEnd.
        if first_byte & 0x80:
            return (first_byte & 0x0F) not in (0, 2)
        frame_type = (first_byte >> 4) & 0x0F
        codec_id = first_byte & 0x0F
        if frame_type == 5:
            return False
        if codec_id == 7 and data_size >= 2 and data[payload_start + 1] in (0, 2):
            return False
        return True
    if tag_type == 8:
        sound_format = (first_byte >> 4) & 0x0F
        if sound_format == 10 and data_size >= 2 and data[payload_start + 1] == 0:
            return False
        return True
    return False


def _parse_tag_at(
    data: bytes,
    pos: int,
    *,
    require_prev_size: bool = True,
) -> _ParsedTag | None:
    if pos < 0 or pos + 11 > len(data):
        return None
    tag_type = data[pos]
    if tag_type not in (8, 9, 18):
        return None
    if data[pos + 8 : pos + 11] != b"\x00\x00\x00":
        return None
    data_size = int.from_bytes(data[pos + 1 : pos + 4], "big")
    tag_total = 11 + data_size
    end = pos + tag_total
    if end > len(data):
        return None
    if require_prev_size:
        if end + 4 > len(data):
            return None
        if int.from_bytes(data[end : end + 4], "big") != tag_total:
            return None
    ts_ms = (data[pos + 7] << 24) | int.from_bytes(data[pos + 4 : pos + 7], "big")
    is_media = _is_media_payload(tag_type, data, pos + 11, data_size)
    return _ParsedTag(pos, end, tag_type, ts_ms, is_media)


def _walk_backward(
    data: bytes,
    end_pos: int,
    min_rel: int,
    max_tags: int | None,
    *,
    cancel_event: threading.Event | None = None,
    deadline: float | None = None,
) -> list[_ParsedTag]:
    tags: list[_ParsedTag] = []
    pos = end_pos
    steps = 0
    while max_tags is None or steps < max_tags:
        if steps & 511 == 0:
            _check_scan_control(cancel_event, deadline)
        if pos - 4 < min_rel:
            break
        prev_size = int.from_bytes(data[pos - 4 : pos], "big")
        if prev_size < 11:
            break
        tag_start = pos - 4 - prev_size
        if tag_start < min_rel:
            break
        tag = _parse_tag_at(data, tag_start, require_prev_size=True)
        if tag is None or tag.end + 4 != pos:
            break
        tags.append(tag)
        pos = tag_start
        steps += 1
        if pos == min_rel:
            break
    tags.reverse()
    return tags


def _scan_head_tags(
    head: bytes,
    first_tag_offset: int,
    cancel_event: threading.Event | None,
    deadline: float | None,
) -> list[_ParsedTag]:
    tags: list[_ParsedTag] = []
    pos = first_tag_offset
    steps = 0
    while pos + 11 <= len(head):
        if steps & 511 == 0:
            _check_scan_control(cancel_event, deadline)
        steps += 1
        tag = _parse_tag_at(head, pos, require_prev_size=True)
        if tag is None:
            break
        tags.append(tag)
        pos = tag.end + 4
    return tags


def _is_chain_corroborated(chain: list[_ParsedTag], tail_base: int, min_rel: int) -> bool:
    if not chain:
        return False
    if tail_base == 0 and chain[0].offset == min_rel:
        return True
    return len(chain) >= 2


def _scan_tail_tags(
    tail: bytes,
    tail_base: int,
    first_tag_offset: int,
    cancel_event: threading.Event | None,
    deadline: float | None,
    *,
    extend_full_window: bool = False,
) -> list[_ParsedTag]:
    length = len(tail)
    min_rel = max(0, first_tag_offset - tail_base)

    # Fast path 1: walk backward along PreviousTagSize from exact EOF (<= 8 tags).
    # Fast path 2: tolerate a single trailing byte (+1 byte) at EOF.
    for end_pos in (length, length - 1):
        if end_pos < min_rel + 15:
            continue
        back_tags = _walk_backward(
            tail,
            end_pos,
            min_rel,
            _MAX_BACKWARD_TAGS,
            cancel_event=cancel_event,
            deadline=deadline,
        )
        if _is_chain_corroborated(back_tags, tail_base, min_rel) and any(
            t.is_media for t in back_tags
        ):
            if extend_full_window and back_tags[0].offset > min_rel:
                prefix = _walk_backward(
                    tail,
                    back_tags[0].offset,
                    min_rel,
                    None,
                    cancel_event=cancel_event,
                    deadline=deadline,
                )
                if prefix:
                    back_tags = prefix + back_tags
            return back_tags

    # Fallback: find the longest self-consistent contiguous tag chain reaching EOF.
    visited_starts: set[int] = set()
    best_chain: list[_ParsedTag] | None = None
    best_key: tuple[int, int] = (-1, -1)

    for slice_size in _TAIL_SEARCH_SLICES:
        scan_start = max(min_rel, length - slice_size)
        matches = 0
        for match in _TAG_HEADER_RE.finditer(tail, scan_start):
            if matches & 511 == 0:
                _check_scan_control(cancel_event, deadline)
            matches += 1
            pos = match.start()
            if pos in visited_starts:
                continue
            seed = _parse_tag_at(tail, pos, require_prev_size=True)
            if seed is None:
                continue

            # Extend backward along PreviousTagSize.
            prefix: list[_ParsedTag] = []
            bpos = pos
            while bpos - 4 >= min_rel:
                prev_size = int.from_bytes(tail[bpos - 4 : bpos], "big")
                if prev_size < 11:
                    break
                prev_start = bpos - 4 - prev_size
                if prev_start < min_rel:
                    break
                prev_tag = _parse_tag_at(tail, prev_start, require_prev_size=True)
                if prev_tag is None or prev_tag.end + 4 != bpos:
                    break
                prefix.append(prev_tag)
                visited_starts.add(prev_start)
                bpos = prev_start
                if bpos == min_rel:
                    break
            prefix.reverse()

            # Extend forward along contiguous tags.
            chain = prefix + [seed]
            visited_starts.add(pos)
            cur = seed.end + 4
            while cur + 11 <= length:
                nxt = _parse_tag_at(tail, cur, require_prev_size=True)
                if nxt is None:
                    break
                chain.append(nxt)
                visited_starts.add(cur)
                cur = nxt.end + 4

            if not _is_chain_corroborated(chain, tail_base, min_rel):
                continue

            reaches_eof = False
            if cur in (length, length - 1):
                reaches_eof = True
            elif cur < length:
                if length - cur < 11:
                    # Truncated final tag header right at EOF: fall back to preceding chain.
                    reaches_eof = True
                elif tail[cur] in (8, 9, 18) and tail[cur + 8 : cur + 11] == b"\x00\x00\x00":
                    final_size = int.from_bytes(tail[cur + 1 : cur + 4], "big")
                    final_end = cur + 11 + final_size
                    if final_end <= length and abs((final_end + 4) - length) <= 1:
                        # Final tag payload is complete and aligns with EOF within +/-1 byte
                        # (e.g. zeroed PreviousTagSize or dropped final byte).
                        final_tag = _parse_tag_at(tail, cur, require_prev_size=False)
                        if final_tag is not None:
                            chain.append(final_tag)
                        reaches_eof = True
                    elif final_end > length:
                        # Final tag payload is truncated at EOF: fall back to preceding chain.
                        reaches_eof = True

            if reaches_eof and any(t.is_media for t in chain):
                key = (len(chain), chain[-1].end)
                if key > best_key:
                    best_key = key
                    best_chain = chain

        if best_chain is not None:
            return best_chain
        if scan_start == min_rel:
            break

    return []


def _window_bytes_per_ms(media_tags: list[_ParsedTag]) -> float | None:
    if len(media_tags) < 2:
        return None
    dt_ms = media_tags[-1].ts_ms - media_tags[0].ts_ms
    db = media_tags[-1].offset - media_tags[0].offset
    if dt_ms <= 0 or db <= 0:
        return None
    return db / dt_ms


def _has_clock_reset(tags: list[_ParsedTag], track: int) -> bool:
    prev_ts: int | None = None
    for tag in tags:
        if not tag.is_media or tag.tag_type != track:
            continue
        if prev_ts is not None and tag.ts_ms + _MAX_DTS_BACKWARD_MS < prev_ts:
            return True
        prev_ts = tag.ts_ms
    return False


def _is_pinned(obj: Any) -> bool:
    return hasattr(obj, "pread") and hasattr(obj, "size") and hasattr(obj, "container_format")


def scan_flv_timing(
    path: str | Path | Any,
    *,
    cancel_event: threading.Event | None = None,
    deadline: float | None = None,
) -> FLVTimingScan:
    """Bounded head/tail FLV scan (<= 8 MiB head + <= 8 MiB tail, <= 16 MiB total)."""
    _check_scan_control(cancel_event, deadline)
    if _is_pinned(path):
        file_size = int(path.size)
        if file_size < 13:
            return FLVTimingScan(is_flv=False, anomaly="invalid_header")
        head = path.pread(min(file_size, _WINDOW), 0)
        if len(head) < 13 or head[:3] != b"FLV" or head[3] != 1:
            return FLVTimingScan(is_flv=False, anomaly="invalid_header")
        data_offset = int.from_bytes(head[5:9], "big")
        if data_offset < 9 or data_offset + 4 > len(head):
            return FLVTimingScan(is_flv=False, anomaly="invalid_header")
        if int.from_bytes(head[data_offset : data_offset + 4], "big") != 0:
            return FLVTimingScan(is_flv=False, anomaly="invalid_header")
        first_tag_offset = data_offset + 4
        if file_size <= _WINDOW:
            tail = head
            tail_base = 0
        else:
            _check_scan_control(cancel_event, deadline)
            tail_base = file_size - _WINDOW
            tail = path.pread(_WINDOW, tail_base)
    else:
        file_path = Path(path)
        if not file_path.is_file():
            return FLVTimingScan(is_flv=False, anomaly="not_found")
        file_size = file_path.stat().st_size
        if file_size < 13:
            return FLVTimingScan(is_flv=False, anomaly="invalid_header")

        with file_path.open("rb") as stream:
            head = stream.read(min(file_size, _WINDOW))
            if len(head) < 13 or head[:3] != b"FLV" or head[3] != 1:
                return FLVTimingScan(is_flv=False, anomaly="invalid_header")
            data_offset = int.from_bytes(head[5:9], "big")
            if data_offset < 9 or data_offset + 4 > len(head):
                return FLVTimingScan(is_flv=False, anomaly="invalid_header")
            if int.from_bytes(head[data_offset : data_offset + 4], "big") != 0:
                return FLVTimingScan(is_flv=False, anomaly="invalid_header")
            first_tag_offset = data_offset + 4

            if file_size <= _WINDOW:
                tail = head
                tail_base = 0
            else:
                _check_scan_control(cancel_event, deadline)
                tail_base = file_size - _WINDOW
                stream.seek(tail_base)
                tail = stream.read(_WINDOW)

    full_coverage = file_size <= 2 * _WINDOW
    head_tags = _scan_head_tags(head, first_tag_offset, cancel_event, deadline)
    tail_tags = _scan_tail_tags(
        tail,
        tail_base,
        first_tag_offset,
        cancel_event,
        deadline,
        extend_full_window=not full_coverage,
    )
    if not head_tags:
        return FLVTimingScan(is_flv=True, anomaly="no_media_tags")
    if not tail_tags:
        return FLVTimingScan(is_flv=True, anomaly="corrupt_tail")

    # Prefer video (9), fall back to audio (8), comparing DTS on the same media track.
    for track in (9, 8):
        head_media = [t for t in head_tags if t.is_media and t.tag_type == track]
        tail_media = [t for t in tail_tags if t.is_media and t.tag_type == track]
        if not head_media or not tail_media:
            continue
        if _has_clock_reset(head_tags, track) or _has_clock_reset(tail_tags, track):
            return FLVTimingScan(is_flv=True, track=track, anomaly="clock_reset")
        first_ts = head_media[0].ts_ms
        last_ts = tail_media[-1].ts_ms
        if last_ts == first_ts:
            if len(head_media) == 1 and len(tail_media) == 1 and tail_base == 0:
                return FLVTimingScan(
                    is_flv=True,
                    first_ts_ms=first_ts,
                    last_ts_ms=last_ts,
                    track=track,
                    anomaly="single_timestamp",
                )
            return FLVTimingScan(
                is_flv=True,
                first_ts_ms=first_ts,
                last_ts_ms=last_ts,
                track=track,
                anomaly="zero_span",
            )
        if last_ts < first_ts:
            return FLVTimingScan(
                is_flv=True,
                first_ts_ms=first_ts,
                last_ts_ms=last_ts,
                track=track,
                anomaly="wraparound",
            )
        span_sec = (last_ts - first_ts) / 1000.0
        if span_sec > _MAX_SPAN_SEC:
            return FLVTimingScan(
                is_flv=True,
                first_ts_ms=first_ts,
                last_ts_ms=last_ts,
                track=track,
                anomaly="implausible_span",
            )
        rates = [
            r
            for r in (_window_bytes_per_ms(head_media), _window_bytes_per_ms(tail_media))
            if r is not None
        ]
        ref_bytes_per_ms = max(rates) if rates else None

        # Compute cross-track media bounds (earliest head DTS to latest tail DTS)
        # across all media tracks passing clock-reset and monotonicity checks.
        cross_first_candidates: list[int] = [first_ts]
        cross_last_candidates: list[int] = [last_ts]
        for other_track in (8, 9):
            if other_track == track:
                continue
            other_head = [t for t in head_tags if t.is_media and t.tag_type == other_track]
            other_tail = [t for t in tail_tags if t.is_media and t.tag_type == other_track]
            if not other_head and not other_tail:
                continue
            if _has_clock_reset(head_tags, other_track) or _has_clock_reset(tail_tags, other_track):
                continue
            if other_head and other_tail and other_tail[-1].ts_ms < other_head[0].ts_ms:
                continue
            # Only widen by a bounded start/end offset (e.g. late video); a far
            # secondary-track timestamp is a jump, not extra content.
            if other_head and abs(other_head[0].ts_ms - first_ts) <= _MAX_TRACK_SKEW_MS:
                cross_first_candidates.append(other_head[0].ts_ms)
            if other_tail and abs(other_tail[-1].ts_ms - last_ts) <= _MAX_TRACK_SKEW_MS:
                cross_last_candidates.append(other_tail[-1].ts_ms)

        media_first_ts = min(cross_first_candidates)
        media_last_ts = max(cross_last_candidates)
        media_span_sec: float | None = None
        if media_last_ts > media_first_ts:
            candidate_span = (media_last_ts - media_first_ts) / 1000.0
            if candidate_span <= _MAX_SPAN_SEC:
                media_span_sec = candidate_span

        return FLVTimingScan(
            is_flv=True,
            span_sec=span_sec,
            first_ts_ms=first_ts,
            last_ts_ms=last_ts,
            track=track,
            file_size=file_size,
            full_coverage=full_coverage,
            ref_bytes_per_ms=ref_bytes_per_ms,
            media_span_sec=media_span_sec,
            media_first_ts_ms=media_first_ts if media_span_sec is not None else None,
            media_last_ts_ms=media_last_ts if media_span_sec is not None else None,
        )

    return FLVTimingScan(is_flv=True, anomaly="no_media_tags")


def scan_duration(
    path: str | Path,
    *,
    cancel_event: threading.Event | None = None,
    deadline: float | None = None,
) -> float | None:
    """Return reliable FLV media duration in seconds via bounded head/tail scan, or None."""
    return scan_flv_timing(path, cancel_event=cancel_event, deadline=deadline).span_sec


def _tags(data: bytes, packet_type: int):
    # StreamID=0, keyframe + AVC, then sequence header (0) or NALUs (1).
    marker = b"\x00\x00\x00\x17" + bytes([packet_type])
    pos = 0
    while (pos := data.find(marker, pos)) >= 0:
        start = pos - 8
        pos += 1
        if start < 0 or data[start] != 9:
            continue
        size = int.from_bytes(data[start + 1:start + 4], "big") + 11
        end = start + size
        if size <= 16 or data[end:end + 4] != size.to_bytes(4, "big"):
            continue
        dts = (data[start + 7] << 24) | int.from_bytes(data[start + 4:start + 7], "big")
        pts = dts + int.from_bytes(data[start + 13:start + 16], "big", signed=True)
        yield start, pts, data[start:end + 4]


@dataclass(frozen=True)
class SparseFLV:
    path: Any
    size: int
    duration: int
    config: bytes
    origin_ms: int
    first_end: int

    @classmethod
    def open_with_reason(cls, path: Path | Any, duration: int) -> tuple[SparseFLV | None, str | None]:
        if not duration or duration <= 0:
            return None, "no_duration"
        if _is_pinned(path):
            if path.container_format() != "flv":
                return None, "not_flv"
            size = int(path.size)
            if size < _MIN_SIZE:
                return None, "below_min_size"
            head = path.pread(_WINDOW, 0)
        else:
            if path.suffix.lower() != ".flv":
                return None, "not_flv"
            size = path.stat().st_size
            if size < _MIN_SIZE:
                return None, "below_min_size"
            with path.open("rb") as stream:
                head = stream.read(_WINDOW)
        if not head.startswith(b"FLV"):
            return None, "invalid_header"
        config = next(_tags(head, 0), None)
        if not config:
            return None, "no_avc_header"
        first = next(_tags(head, 1), None)
        if not first or config[0] >= first[0]:
            return None, "no_first_keyframe"
        return cls(path, size, duration, config[2], first[1], first[0] + len(first[2])), None

    @classmethod
    def open(cls, path: Path | Any, duration: int) -> SparseFLV | None:
        reader, _ = cls.open_with_reason(path, duration)
        return reader

    def _read_at(self, offset: int, length: int) -> bytes:
        if _is_pinned(self.path):
            return self.path.pread(length, offset)
        with self.path.open("rb") as stream:
            stream.seek(offset)
            return stream.read(length)

    def next_keyframe(self, dest: Path) -> int | None:
        """Try one more bounded window after an undecodable opening keyframe."""
        data = self._read_at(self.first_end, _WINDOW)
        for _, pts, tag in _tags(data, 1):
            ts = round((pts - self.origin_ms) / 1000)
            if 0 < ts < self.duration and ts <= 10:
                dest.write_bytes(_HEADER + self.config + tag)
                return ts
        return None

    def sample(self, target: int, dest: Path) -> int | None:
        # Correct the byte estimate once for variable bitrate. Never label a
        # frame with the estimated timestamp, even when correction misses.
        rate = self.size / self.duration
        offset = int(rate * target)
        best = None
        for _ in range(2):
            base = max(0, min(self.size - _WINDOW, offset - _WINDOW // 2))
            data = self._read_at(base, _WINDOW)
            for pos, pts, tag in _tags(data, 1):
                ts = round((pts - self.origin_ms) / 1000)
                if 0 <= ts < self.duration and (
                    best is None or abs(ts - target) < abs(best[0] - target)
                ):
                    best = ts, tag
                    offset = base + pos + int(rate * (target - ts))
            if best and abs(best[0] - target) <= 5:
                break
            if not best:
                offset = base + _WINDOW + _WINDOW // 2 - 1024**2
        if best is None:
            return None
        dest.write_bytes(_HEADER + self.config + best[1])
        return best[0]
