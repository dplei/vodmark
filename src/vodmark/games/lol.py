from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from vodmark.models import GameSegment

logger = logging.getLogger(__name__)

# Normalized ROI boxes (left, top, right, bottom) for standard 16:9 League of Legends HUD.
TOP_RIGHT_CLOCK_ROI = (0.90, 0.00, 1.00, 0.06)
BOTTOM_HP_BAR_ROI = (0.36, 0.90, 0.58, 0.98)
BOTTOM_HUD_STRIP_ROI = (0.28, 0.81, 0.70, 1.00)


@dataclass
class FrameObservation:
    """Observed signals from a single sampled frame."""

    ts: int
    clock_sec: int | None = None
    hud_in_game: bool = False

    @property
    def inferred_start(self) -> int | None:
        if self.clock_sec is None:
            return None
        return self.ts - self.clock_sec


def crop_normalized(img: Image.Image, roi: tuple[float, float, float, float]) -> Image.Image:
    w, h = img.size
    box = (
        int(w * roi[0]),
        int(h * roi[1]),
        int(w * roi[2]),
        int(h * roi[3]),
    )
    return img.crop(box)


def is_lol_hud_present(img: Image.Image) -> bool:
    """Fast structural pixel heuristic detecting the LoL bottom-center HP/mana bar.

    Checks both green/blue pixel ratios and basic spatial structure (a horizontal
    green bar framed by dark/non-green HUD rows) to reject full-area green screens
    such as card-game tablecloths, grass scenes, or scattered green foliage.
    """
    crop = crop_normalized(img, BOTTOM_HP_BAR_ROI).convert("RGB")
    if crop.width > 120 or crop.height > 48:
        crop = crop.resize((110, 40), Image.Resampling.BILINEAR)
    arr = np.asarray(crop, dtype=np.int16)
    total = arr.shape[0] * arr.shape[1]
    if total == 0:
        return False
    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]
    green_mask = (g > 100) & ((g - r) > 30) & ((g - b) > 25)
    blue_mask = (b > 100) & ((b - r) > 35) & (g > 50)
    dark_mask = (r < 90) & (g < 90) & (b < 90)

    gr = float(np.count_nonzero(green_mask)) / total
    br = float(np.count_nonzero(blue_mask)) / total
    if not (gr > 0.015 or (gr > 0.008 and br > 0.01)):
        return False
    # Reject full-area green backgrounds (e.g. card-game felt tables or meadows).
    if gr > 0.70:
        return False

    row_green_ratio = green_mask.mean(axis=1)
    max_row_green = float(row_green_ratio.max())
    non_green_row_fraction = float((row_green_ratio < 0.10).mean())
    dark_ratio = float(np.count_nonzero(dark_mask)) / total

    # LoL HP bar forms a horizontal band (>=10% of ROI width in at least one row)
    # surrounded by non-green rows and dark HUD framing.
    return max_row_green >= 0.10 and non_green_row_fraction >= 0.15 and dark_ratio >= 0.10


def cluster_clock_observations(
    observations: list[FrameObservation],
    *,
    tolerance_sec: int = 15,
    min_samples: int = 2,
    video_duration_sec: int | None = None,
) -> list[GameSegment]:
    """Group frame observations into matches via 1D clustering on (video_ts - game_clock)."""
    clusters: list[tuple[list[int], list[int]]] = []  # (inferred_starts, sample_timestamps)
    for obs in observations:
        inf = obs.inferred_start
        if inf is None:
            continue
        matched = False
        for starts, ts_list in clusters:
            sorted_starts = sorted(starts)
            median = sorted_starts[len(sorted_starts) // 2]
            if abs(median - inf) <= tolerance_sec:
                starts.append(inf)
                ts_list.append(obs.ts)
                matched = True
                break
        if not matched:
            clusters.append(([inf], [obs.ts]))

    segments: list[GameSegment] = []
    valid = [c for c in clusters if len(c[1]) >= min_samples]
    valid.sort(key=lambda c: sorted(c[0])[len(c[0]) // 2])

    for idx, (starts, ts_list) in enumerate(valid, start=1):
        sorted_starts = sorted(starts)
        raw_median = sorted_starts[len(sorted_starts) // 2]
        continues_from_prev = raw_median < 0 or (min(ts_list) == 0 and raw_median <= 15)
        median_start = max(0, raw_median)
        last_ts = max(ts_list)
        continues = video_duration_sec is not None and (video_duration_sec - last_ts) <= 90
        segments.append(
            GameSegment(
                index=idx,
                start_sec=median_start,
                end_sec=last_ts,
                confidence=min(1.0, 0.7 + 0.02 * len(ts_list)),
                detection_method="clock_ocr",
                continues_from_prev_part=continues_from_prev,
                continues_to_next_part=continues,
                sample_count=len(ts_list),
            )
        )
    return segments


def segment_hud_observations(
    observations: list[FrameObservation],
    *,
    gap_merge_sec: int = 48,
    min_game_duration_sec: int = 120,
    video_duration_sec: int | None = None,
) -> list[GameSegment]:
    """Fallback/sprite segmentation using binary HUD presence flags with gap smoothing."""
    ordered = sorted(observations, key=lambda o: o.ts)
    raw: list[tuple[int, int, int]] = []
    start: int | None = None
    last_true = 0
    count = 0

    for obs in ordered:
        if obs.hud_in_game:
            if start is None:
                start = obs.ts
                count = 1
            else:
                count += 1
            last_true = obs.ts
        elif start is not None and (obs.ts - last_true) > gap_merge_sec:
            if (last_true - start) >= min_game_duration_sec:
                raw.append((start, last_true, count))
            start = None
            count = 0

    if start is not None and (last_true - start) >= min_game_duration_sec:
        raw.append((start, last_true, count))

    segments: list[GameSegment] = []
    for idx, (s, e, cnt) in enumerate(raw, start=1):
        continues_from_prev = s == 0
        continues = video_duration_sec is not None and (video_duration_sec - e) <= 30
        segments.append(
            GameSegment(
                index=idx,
                start_sec=s,
                end_sec=e,
                confidence=0.85,
                detection_method="hud_heuristic",
                continues_from_prev_part=continues_from_prev,
                continues_to_next_part=continues,
                sample_count=cnt,
            )
        )
    return segments


def stack_hud_strips(strips: list[Image.Image], max_width: int = 800) -> Image.Image:
    """Vertically stack cropped HUD strips into a single compact image for VLM."""
    if not strips:
        raise ValueError("No HUD strips to stack.")
    target_w = min(max_width, max(img.width for img in strips))
    resized: list[Image.Image] = []
    for img in strips:
        rgb = img.convert("RGB")
        if rgb.width != target_w:
            new_h = max(1, int(rgb.height * (target_w / rgb.width)))
            rgb = rgb.resize((target_w, new_h), Image.Resampling.LANCZOS)
        resized.append(rgb)

    total_h = sum(img.height for img in resized)
    canvas = Image.new("RGB", (target_w, total_h))
    y = 0
    for img in resized:
        canvas.paste(img, (0, y))
        y += img.height
    return canvas


def save_compact_hud_jpeg(
    image: Image.Image,
    out_path: str | Path,
    *,
    max_bytes: int = 100_000,
    min_width: int = 480,
) -> int:
    """Save stacked HUD strips as a compact JPEG under max_bytes when possible."""
    path = Path(out_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    current = image.convert("RGB")
    best_data: bytes | None = None

    while True:
        for quality in (85, 75, 65, 55, 45):
            buf = io.BytesIO()
            current.save(buf, format="JPEG", quality=quality, optimize=True)
            data = buf.getvalue()
            best_data = data
            if len(data) <= max_bytes:
                path.write_bytes(data)
                return len(data)

        if current.width <= min_width:
            break
        next_w = max(min_width, int(current.width * 0.85))
        next_h = max(1, int(current.height * (next_w / current.width)))
        current = current.resize((next_w, next_h), Image.Resampling.LANCZOS)

    assert best_data is not None
    if len(best_data) > max_bytes:
        logger.warning(
            "Compact HUD JPEG exceeded max_bytes budget (%d > %d bytes) at min_width=%d; saving best effort to %s",
            len(best_data),
            max_bytes,
            min_width,
            path,
        )
    path.write_bytes(best_data)
    return len(best_data)
