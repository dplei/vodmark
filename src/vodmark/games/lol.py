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


@dataclass
class SegmentCandidateMeta:
    """Internal per-segment evidence metadata used by v2 refinement and boundary logic."""

    segment: GameSegment
    raw_start: int | None
    first_obs_ts: int
    last_obs_ts: int
    last_clock_sec: int | None
    hud_count: int


@dataclass
class DetectionV2Result:
    """Output of v2 LoL match detection with per-segment metadata and exclusion reasons."""

    segments: list[GameSegment]
    meta: list[SegmentCandidateMeta]
    excluded_reasons: list[str]


def _append_unique(items: list[str], value: str) -> None:
    if value not in items:
        items.append(value)


def _is_explicit_off_game(obs: FrameObservation) -> bool:
    return obs.clock_sec is None and not obs.hud_in_game


def _clocks_conflict(prev_o: FrameObservation, curr_o: FrameObservation, tolerance_sec: int) -> bool:
    if prev_o.clock_sec is None or curr_o.clock_sec is None:
        return False
    prev_inf = prev_o.inferred_start
    curr_inf = curr_o.inferred_start
    assert prev_inf is not None and curr_inf is not None
    return curr_o.clock_sec <= prev_o.clock_sec or abs(curr_inf - prev_inf) > tolerance_sec


def finalize_cross_part_flags_v2(
    candidates: list[SegmentCandidateMeta],
    observations: list[FrameObservation],
    *,
    video_duration_sec: int | None = None,
    tolerance_sec: int = 15,
    head_boundary_sec: int | None = None,
    tail_boundary_sec: int = 15,
    excluded_reasons: list[str] | None = None,
) -> list[SegmentCandidateMeta]:
    """Finalize cross-part flags, clamp trusted boundaries, prevent overlaps, and re-index."""
    ordered_obs = sorted(observations, key=lambda o: o.ts)
    head_limit = tolerance_sec if head_boundary_sec is None else head_boundary_sec

    # Sort and normalize first so cross-part checks always inspect the true first/last segments.
    normalized: list[SegmentCandidateMeta] = []
    for item in sorted(candidates, key=lambda c: (c.segment.start_sec, c.first_obs_ts)):
        seg = item.segment
        seg.continues_from_prev_part = False
        seg.continues_to_next_part = False
        seg.start_sec = max(0, seg.start_sec)
        if video_duration_sec is not None and video_duration_sec > 0:
            seg.end_sec = min(video_duration_sec, seg.end_sec)
        if normalized:
            prev_seg = normalized[-1].segment
            if prev_seg.end_sec > seg.start_sec:
                if item.raw_start is not None and normalized[-1].last_obs_ts <= seg.start_sec:
                    prev_seg.end_sec = seg.start_sec
                else:
                    seg.start_sec = max(seg.start_sec, prev_seg.end_sec)
        if seg.start_sec >= seg.end_sec:
            if excluded_reasons is not None:
                _append_unique(excluded_reasons, "degenerate_segment")
            continue
        normalized.append(item)

    if normalized:
        first = normalized[0]
        has_pre_off_game = any(
            o.ts < first.first_obs_ts and _is_explicit_off_game(o)
            for o in ordered_obs
        )
        has_pre_other_clock = (
            first.raw_start is not None
            and any(
                o.ts < first.first_obs_ts
                and o.clock_sec is not None
                and o.inferred_start is not None
                and abs(o.inferred_start - first.raw_start) > tolerance_sec
                for o in ordered_obs
            )
        )
        if (
            first.segment.detection_method == "clock_ocr"
            and first.raw_start is not None
            and first.raw_start < -tolerance_sec
            and first.first_obs_ts <= head_limit
            and not has_pre_off_game
            and not has_pre_other_clock
        ):
            first.segment.continues_from_prev_part = True
            first.segment.start_sec = 0

        last = normalized[-1]
        if video_duration_sec is not None and video_duration_sec > 0:
            has_post_off_game = any(
                o.ts > last.segment.end_sec and _is_explicit_off_game(o)
                for o in ordered_obs
            )
            if last.raw_start is not None:
                has_post_other_clock = any(
                    o.ts > last.segment.end_sec
                    and o.clock_sec is not None
                    and o.inferred_start is not None
                    and abs(o.inferred_start - last.raw_start) > tolerance_sec
                    for o in ordered_obs
                )
            else:
                has_post_other_clock = any(
                    o.ts > last.segment.end_sec and o.clock_sec is not None
                    for o in ordered_obs
                )
            near_tail = (video_duration_sec - last.segment.end_sec) <= tail_boundary_sec
            if near_tail and not has_post_off_game and not has_post_other_clock:
                last.segment.continues_to_next_part = True
                last.segment.end_sec = video_duration_sec

    for idx, item in enumerate(normalized, start=1):
        item.segment.index = idx

    return normalized


def detect_lol_segments_v2(
    observations: list[FrameObservation],
    *,
    tolerance_sec: int = 15,
    min_samples: int = 2,
    gap_merge_sec: int = 48,
    min_game_duration_sec: int = 120,
    video_duration_sec: int | None = None,
    allow_hud_fallback: bool = True,
    max_hud_gap_sec: int | None = None,
) -> DetectionV2Result:
    """v2 per-segment LoL match detection with clock progress + player HUD verification.

    - Requires multi-frame advancing clock + >=2 player HUD observations for clock_ocr segments.
    - Scans uncovered intervals for clock-occluded player HUD matches (coexists with clock_ocr).
    - Splits on clock resets, preserves gaps, rejects isolated color / clock-only false positives,
      and records machine-readable exclusion reasons.
    """
    excluded: list[str] = []
    # Deduplicate by timestamp while keeping chronological order.
    by_ts: dict[int, FrameObservation] = {}
    for obs in sorted(observations, key=lambda o: o.ts):
        by_ts[obs.ts] = obs
    ordered = list(by_ts.values())
    if not ordered:
        return DetectionV2Result(segments=[], meta=[], excluded_reasons=excluded)

    # Detect static / non-advancing clock runs (e.g. paused replay or static overlay).
    non_advancing_ts: set[int] = set()
    clock_obs = [o for o in ordered if o.clock_sec is not None]
    for prev_o, curr_o in zip(clock_obs, clock_obs[1:]):
        if curr_o.ts > prev_o.ts and curr_o.clock_sec == prev_o.clock_sec:
            non_advancing_ts.add(prev_o.ts)
            non_advancing_ts.add(curr_o.ts)
            _append_unique(excluded, "non_advancing_clock")

    def _has_off_game_between(lo_ts: int, hi_ts: int) -> bool:
        return any(lo_ts < o.ts < hi_ts and _is_explicit_off_game(o) for o in ordered)

    # Phase A: Cluster advancing clock observations (never merge clock resets or across explicit off-game).
    clusters: list[list[FrameObservation]] = []
    for obs in clock_obs:
        if obs.ts in non_advancing_ts:
            continue
        inf = obs.inferred_start
        assert inf is not None and obs.clock_sec is not None
        best_cluster: list[FrameObservation] | None = None
        best_dist = tolerance_sec + 1
        for cluster in clusters:
            last_o = cluster[-1]
            assert last_o.clock_sec is not None
            if obs.ts <= last_o.ts or obs.clock_sec <= last_o.clock_sec:
                continue
            if _has_off_game_between(last_o.ts, obs.ts):
                continue
            starts = sorted(o.inferred_start for o in cluster if o.inferred_start is not None)
            median = starts[len(starts) // 2]
            dist = abs(median - inf)
            if dist <= tolerance_sec and dist < best_dist:
                best_dist = dist
                best_cluster = cluster
        if best_cluster is not None:
            best_cluster.append(obs)
        else:
            clusters.append([obs])

    ext_max_gap = (
        max_hud_gap_sec
        if max_hud_gap_sec is not None
        else max(gap_merge_sec, min_game_duration_sec * 2)
    )
    clock_candidates: list[SegmentCandidateMeta] = []
    single_clock_obs: list[FrameObservation] = []
    for cluster in clusters:
        if len(cluster) < min_samples:
            single_clock_obs.extend(cluster)
            continue
        starts = sorted(o.inferred_start for o in cluster if o.inferred_start is not None)
        raw_start = starts[len(starts) // 2]
        first_ts = cluster[0].ts
        last_ts = cluster[-1].ts
        last_clock = cluster[-1].clock_sec

        # Count player HUD observations belonging to this match interval.
        cluster_hud = sum(1 for o in cluster if o.hud_in_game)
        interior_hud = sum(
            1
            for o in ordered
            if first_ts < o.ts < last_ts and o.clock_sec is None and o.hud_in_game
        )
        hud_count = cluster_hud + interior_hud
        if hud_count == 0:
            _append_unique(excluded, "clock_without_player_hud")
            continue
        if hud_count < 2:
            _append_unique(excluded, "insufficient_player_hud")
            continue

        # A continuing match may have a readable HUD before the first OCR hit.
        # Only attach that prefix if the uninterrupted evidence reaches the part head.
        prefix_count = 0
        if raw_start < -tolerance_sec and first_ts > tolerance_sec:
            head_ts = first_ts
            for obs in reversed(ordered):
                if obs.ts >= first_ts:
                    continue
                if obs.clock_sec is not None or not obs.hud_in_game or head_ts - obs.ts > ext_max_gap:
                    break
                head_ts = obs.ts
                prefix_count += 1
            if head_ts <= tolerance_sec:
                first_ts = head_ts
                hud_count += prefix_count
            else:
                prefix_count = 0

        inferred_clamped = max(0, raw_start)
        has_off_in_inferred = any(
            inferred_clamped <= o.ts < first_ts and _is_explicit_off_game(o)
            for o in ordered
        )
        if has_off_in_inferred or (raw_start < -tolerance_sec and first_ts > tolerance_sec):
            start_sec = first_ts
        else:
            start_sec = inferred_clamped
        end_sec = min(video_duration_sec, last_ts) if video_duration_sec is not None else last_ts
        seg = GameSegment(
            index=0,
            start_sec=start_sec,
            end_sec=end_sec,
            confidence=min(1.0, 0.7 + 0.02 * len(cluster)),
            detection_method="clock_ocr",
            sample_count=len(cluster) + prefix_count,
        )
        clock_candidates.append(
            SegmentCandidateMeta(
                segment=seg,
                raw_start=raw_start,
                first_obs_ts=first_ts,
                last_obs_ts=last_ts,
                last_clock_sec=last_clock,
                hud_count=hud_count,
            )
        )

    clock_candidates.sort(key=lambda c: (c.segment.start_sec, c.first_obs_ts))

    # Phase A-ext: Merge contiguous clock-missing player-HUD tails into their preceding clock match,
    # stopping at explicit off-game, any clock observation, the next match, or an oversized hole.
    for idx, cand in enumerate(clock_candidates):
        next_bound = (
            clock_candidates[idx + 1].segment.start_sec
            if idx + 1 < len(clock_candidates)
            else None
        )
        prev_ts = cand.last_obs_ts
        ext_count = 0
        for obs in ordered:
            if obs.ts <= cand.last_obs_ts:
                continue
            if next_bound is not None and obs.ts >= next_bound:
                break
            if (obs.ts - prev_ts) > ext_max_gap:
                break
            if obs.clock_sec is not None or not obs.hud_in_game:
                break
            ext_count += 1
            prev_ts = obs.ts
        if ext_count > 0:
            cand.last_obs_ts = prev_ts
            cand.segment.end_sec = (
                min(video_duration_sec, prev_ts) if video_duration_sec is not None else prev_ts
            )
            cand.hud_count += ext_count
            cand.segment.sample_count += ext_count

    # Phase B: Scan uncovered intervals for clock-occluded player HUD matches.
    hud_candidates: list[SegmentCandidateMeta] = []
    if allow_hud_fallback:
        covered = [(c.segment.start_sec, c.segment.end_sec) for c in clock_candidates]

        def _is_covered(ts: int) -> bool:
            return any(lo <= ts <= hi for lo, hi in covered)

        # Partition uncovered observations into disjoint windows separated by covered intervals.
        windows: list[list[FrameObservation]] = []
        current_win: list[FrameObservation] = []
        for obs in ordered:
            if _is_covered(obs.ts) or obs.ts in non_advancing_ts:
                if current_win:
                    windows.append(current_win)
                    current_win = []
                continue
            current_win.append(obs)
        if current_win:
            windows.append(current_win)

        for win in windows:
            run: list[FrameObservation] = []
            last_true = 0
            last_clock_obs: FrameObservation | None = None

            def _flush_run(r: list[FrameObservation]) -> None:
                if not r:
                    return
                if len(r) < 2:
                    _append_unique(excluded, "isolated_hud_color")
                    return
                span = r[-1].ts - r[0].ts
                if span < min_game_duration_sec:
                    _append_unique(excluded, "short_hud_run")
                    return
                seg = GameSegment(
                    index=0,
                    start_sec=r[0].ts,
                    end_sec=r[-1].ts,
                    confidence=0.85,
                    detection_method="hud_heuristic",
                    sample_count=len(r),
                )
                hud_candidates.append(
                    SegmentCandidateMeta(
                        segment=seg,
                        raw_start=None,
                        first_obs_ts=r[0].ts,
                        last_obs_ts=r[-1].ts,
                        last_clock_sec=None,
                        hud_count=len(r),
                    )
                )

            for obs in win:
                if obs.hud_in_game:
                    clock_conflict = (
                        obs.clock_sec is not None
                        and last_clock_obs is not None
                        and _clocks_conflict(last_clock_obs, obs, tolerance_sec)
                    )
                    gap_too_large = (
                        bool(run)
                        and max_hud_gap_sec is not None
                        and (obs.ts - last_true) > max_hud_gap_sec
                    )
                    if run and (clock_conflict or gap_too_large):
                        _flush_run(run)
                        run = [obs]
                        last_clock_obs = obs if obs.clock_sec is not None else None
                    else:
                        run.append(obs)
                        if obs.clock_sec is not None:
                            last_clock_obs = obs
                    last_true = obs.ts
                elif run and (
                    (
                        obs.clock_sec is not None
                        and last_clock_obs is not None
                        and _clocks_conflict(last_clock_obs, obs, tolerance_sec)
                    )
                    or (obs.ts - last_true) > gap_merge_sec
                ):
                    _flush_run(run)
                    run = []
                    last_clock_obs = None
            _flush_run(run)

    # Record single_clock_sample only for lone clock frames not already absorbed by a HUD match.
    all_candidates = clock_candidates + hud_candidates
    for lone in single_clock_obs:
        if not any(c.segment.start_sec <= lone.ts <= c.segment.end_sec for c in all_candidates):
            _append_unique(excluded, "single_clock_sample")

    finalized = finalize_cross_part_flags_v2(
        all_candidates,
        ordered,
        video_duration_sec=video_duration_sec,
        tolerance_sec=tolerance_sec,
        excluded_reasons=excluded,
    )
    return DetectionV2Result(
        segments=[c.segment for c in finalized],
        meta=finalized,
        excluded_reasons=excluded,
    )


def stack_hud_strips(
    strips: list[Image.Image],
    max_width: int = 800,
    *,
    uniform_row_height: bool = False,
) -> Image.Image:
    """Vertically stack cropped HUD strips into a single compact image for VLM/icon matching."""
    if not strips:
        raise ValueError("No HUD strips to stack.")
    target_w = min(max_width, max(img.width for img in strips))
    resized: list[Image.Image] = []
    if uniform_row_height:
        first = strips[0]
        target_h = (
            max(1, int(first.height * (target_w / first.width)))
            if first.width != target_w
            else first.height
        )
        for img in strips:
            rgb = img.convert("RGB")
            if rgb.size != (target_w, target_h):
                rgb = rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)
            resized.append(rgb)
    else:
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
