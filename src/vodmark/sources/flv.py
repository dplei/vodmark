"""Bounded random access to AVC keyframes in large live FLV recordings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

_MIN_SIZE = 512 * 1024**2
_WINDOW = 8 * 1024 * 1024
_HEADER = b"FLV\x01\x01\x00\x00\x00\x09\x00\x00\x00\x00"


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
    path: Path
    size: int
    duration: int
    config: bytes
    origin_ms: int
    first_end: int

    @classmethod
    def open(cls, path: Path, duration: int) -> SparseFLV | None:
        if not duration or path.suffix.lower() != ".flv" or path.stat().st_size < _MIN_SIZE:
            return None
        with path.open("rb") as stream:
            head = stream.read(_WINDOW)
        if not head.startswith(b"FLV"):
            return None
        config = next(_tags(head, 0), None)
        first = next(_tags(head, 1), None)
        if not config or not first or config[0] >= first[0]:
            return None
        return cls(path, path.stat().st_size, duration, config[2], first[1], first[0] + len(first[2]))

    def next_keyframe(self, dest: Path) -> int | None:
        """Try one more bounded window after an undecodable opening keyframe."""
        with self.path.open("rb") as stream:
            stream.seek(self.first_end)
            data = stream.read(_WINDOW)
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
        with self.path.open("rb") as stream:
            for _ in range(2):
                base = max(0, min(self.size - _WINDOW, offset - _WINDOW // 2))
                stream.seek(base)
                data = stream.read(_WINDOW)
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
