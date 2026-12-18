"""Offline LoL benchmark. See docs/evaluation.md for the trusted local manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

from vodmark import __version__, icons
from vodmark.contract import (MAX_HUD_JPEG_BYTES, build_v2_extraction_response,
                              parse_strict_json, validate_vod_reason, validate_vod_timeline)
from vodmark.ffmpeg import DurationProbeError, open_pinned_media
from vodmark.lol_policy import LOL_V2_POLICY
from vodmark.resolve import Material, Resolver, parse_request
from vodmark.sources.local import extract_local_video

FLAGS = ("continues_from_prev_part", "continues_to_next_part")


def match_intervals(predictions, truth):
    """Maximum-cardinality matching at IoU >= 0.8, preferring higher IoU edges."""
    edges = []
    for a, b in predictions:
        scores = [(min(b, d) - max(a, c)) / (max(b, d) - min(a, c)) for c, d in truth]
        edges.append([i for i in sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
                      if scores[i] >= .8])
    owners = {}

    def assign(p, seen):
        for i in edges[p]:
            if i in seen:
                continue
            seen.add(i)
            if i not in owners or assign(owners[i], seen):
                owners[i] = p
                return True
        return False

    for p in range(len(edges)):
        assign(p, set())
    return {p: i for i, p in owners.items()}


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _cpu():
    t = os.times()
    return t.user + t.system + t.children_user + t.children_system


def _extract(path, part_id, workers, timings):
    cfg = LOL_V2_POLICY.to_pipeline_config(workers=workers)
    with tempfile.TemporaryDirectory() as temp, open_pinned_media(str(path), path.parent) as video:
        hud = Path(temp) / "hud.jpg"
        result = extract_local_video(video, cfg, hud_out=hud)
        timings.update(result.stage_timings)
        body = build_v2_extraction_response(
            result, policy=LOL_V2_POLICY, hud_jpeg_bytes=hud.read_bytes() if hud.exists() else None)
        probe = dict(part_id=part_id, profile="lol", duration_sec=result.duration_sec, extraction=body)
        return parse_request(json.dumps(probe).encode()), result.duration_sec, result.partial


def _locate(sample, material, counts):
    games = sample["games"]
    truth = validate_vod_timeline(games)
    pred = material.timeline
    ranges = [(p["start_sec"], p["end_sec"]) for p in pred]
    matches = match_intervals(ranges, [(g["start_sec"], g["end_sec"]) for g in truth])
    counts.update(predicted=len(pred), matches=len(matches), missing_hud=len(pred) - len(material.indices),
                  positive_parts=int(bool(games)), false_skip=int(bool(games) and material.status == "skipped"))
    for i, j in matches.items():
        for key in ("start_sec", "end_sec"):
            counts[key] += abs(pred[i][key] - truth[j][key])
        counts["flags"] += sum(pred[i][k] == truth[j][k] for k in FLAGS)
    for i, (a, b) in enumerate(ranges):
        if i in matches:
            continue
        for region in sample.get("other", []):
            if min(b, region["end_sec"]) > max(a, region["start_sec"]):
                counts["mixed_false_positive"] += 1
                break
    return matches


def _recognize(sample, material, resolver, labels, matches, counts, row):
    start = time.monotonic()
    plan = resolver.prepare(material)
    row["seconds"]["icons"] = time.monotonic() - start
    counts.update(eligible=int(bool(material.indices)), hud=len(material.indices),
                  direct=len(material.indices) - len(plan.remaining), pending=len(plan.remaining))
    content = error = None
    if "replay" in sample and sample["replay"]["indices"] != plan.remaining:
        raise ValueError("replay row mapping changed")
    if plan.remaining and "replay" in sample:
        replay = sample["replay"]
        counts.update(calls=1, sent=len(plan.remaining))
        error = validate_vod_reason(replay.get("error"))
        if not error:
            content = json.dumps({"games": replay["games"]})
        tokens = replay.get("tokens")
        if tokens is None:
            counts["usage_missing"] += 1
        elif type(tokens) is int and tokens >= 0:
            counts["tokens"] += tokens
        else:
            raise ValueError("invalid token count")
    response = plan.finish(content, error=error)
    row["status"] = response["status"]
    row["reason"] = response.get("reason")
    row["remaining"] = plan.remaining
    counts["rejected"] += sum(v == "non_lol_rejected" for v in plan.decisions.values())
    counts["call_errors"] += int(bool(counts["calls"] and
                                      (error or row["reason"] == "vlm_invalid_response")))
    predicted = []
    for i, item in enumerate(response["timeline"]):
        hero = resolver.ids.get(item["title"])
        predicted.append(hero)
        if hero is None:
            continue
        correct = i in matches and hero == labels[matches[i]]
        counts.update(named=1, correct=int(correct))
        counts["direct_correct"] += int(bool(plan.timeline[i]["title"]) and correct)
        counts["non_lol_named"] += int(i in matches and labels[matches[i]] is None)
    row["heroes"] = predicted


def _ratio(n, d):
    return {"n": n, "d": d, "value": round(n / d, 5) if d else None}


def _percentiles(values):
    data = sorted(values)
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in data):
        raise ValueError("invalid measurement")
    n = len(data)
    return dict(n=n, p50=data[math.ceil(n * .5) - 1] if n else None,
                p95=data[math.ceil(n * .95) - 1] if n else None)


def _observed(records):
    """Optional measurements from an approved run, never inferred from offline predictions."""
    calls = eligible = sent = hud = errors = tokens = missing = rejected = 0
    statuses, reasons = Counter(), Counter()
    for record in records:
        status = record["status"]
        if status not in ("completed", "partial", "skipped", "failed", "transport_error"):
            raise ValueError("invalid observed status")
        statuses[status] += 1
        reason = validate_vod_reason(record.get("reason"))
        if reason:
            reasons[reason] += 1
        n, m = record["hud_rows"], record["sent_rows"]
        if type(n) is not int or type(m) is not int or not 0 <= m <= n <= 12:
            raise ValueError("invalid observed row counts")
        rejected_rows = record.get("rejected_rows", 0)
        usage = record.get("tokens")
        if type(rejected_rows) is not int or not 0 <= rejected_rows <= m:
            raise ValueError("invalid rejected row count")
        if usage is not None and (type(usage) is not int or usage < 0):
            raise ValueError("invalid usage")
        if type(record.get("lease_timeout", False)) is not bool or (m and type(record["call_error"]) is not bool):
            raise ValueError("expected boolean measurement")
        hud += n
        sent += m
        eligible += n > 0
        if m:
            calls += 1
            errors += record["call_error"]
            rejected += rejected_rows
            missing += usage is None
            tokens += usage or 0
    out = dict(parts=len(records), statuses=statuses, reasons=reasons,
               failure_rate=_ratio(statuses["failed"] + statuses["transport_error"], len(records)),
               call_rate=_ratio(calls, eligible), sent_rate=_ratio(sent, hud),
               rejection_rate=_ratio(rejected, sent), call_error_rate=_ratio(errors, calls),
               tokens=tokens, usage_missing=missing)
    for key in ("read_bytes", "temp_bytes", "rss_bytes", "cpu_sec", "extract_sec", "resolve_sec"):
        out[key] = _percentiles(r[key] for r in records if key in r)
    leases = [r["lease_timeout"] for r in records if "lease_timeout" in r]
    out["lease_timeout_rate"] = _ratio(sum(leases), len(leases))
    return out


def _summary(rows, video, recognition):
    c = Counter()
    times = defaultdict(list)
    for row in rows:
        c.update(row["counts"])
        for name, seconds in row["seconds"].items():
            times[name].append(seconds)
    out = dict(parts=len(rows), statuses=Counter(r["status"] for r in rows),
               reasons=Counter(r["reason"] for r in rows if r["reason"]),
               failure_rate=_ratio(sum(r["status"] == "failed" for r in rows), len(rows)))
    if video:
        hits = c["matches"]
        out.update(precision=_ratio(hits, c["predicted"]), recall=_ratio(hits, c["games"]),
                   f1=_ratio(2 * hits, c["games"] + c["predicted"]),
                   missed=c["games"] - hits, mixed_false_positive=c["mixed_false_positive"],
                   start_mae_sec=_ratio(c["start_sec"], hits), end_mae_sec=_ratio(c["end_sec"], hits),
                   flag_accuracy=_ratio(c["flags"], 2 * hits),
                   false_skip_rate=_ratio(c["false_skip"], c["positive_parts"]),
                   no_hud_rate=_ratio(c["missing_hud"], c["predicted"]),
                   degraded_rate=_ratio(c["degraded"], len(rows)),
                   extraction_statuses=Counter(r["extraction"] for r in rows))
    if recognition:
        out.update(direct_rate=_ratio(c["direct"], c["hud"]),
                   direct_accuracy=_ratio(c["direct_correct"], c["direct"]),
                   named_accuracy=_ratio(c["correct"], c["named"]),
                   all_accuracy=_ratio(c["correct"], c["games"]), non_lol_named=c["non_lol_named"],
                   fallback_needed=_ratio(c["pending"], c["hud"]),
                   call_rate=_ratio(c["calls"], c["eligible"]), sent_rate=_ratio(c["sent"], c["hud"]),
                   rejection_rate=_ratio(c["rejected"], c["sent"]),
                   call_error_rate=_ratio(c["call_errors"], c["calls"]),
                   tokens=c["tokens"], usage_missing=c["usage_missing"])
    out["seconds"] = {key: _percentiles(values) for key, values in times.items()}
    return out


def evaluate(samples, root, index=None, workers=2):
    resolver = Resolver(icons.load(index)) if index else None
    if type(workers) is not int or workers <= 0:
        raise ValueError("workers must be positive")
    groups, observed = defaultdict(list), defaultdict(list)
    splits, ids, hashes = {}, set(), set()
    if not isinstance(samples, list) or not samples:
        raise ValueError("expected a nonempty sample list")
    for sample in samples:
        part = validate_vod_reason(sample["id"])
        group = validate_vod_reason(sample["group"])
        split = sample.get("split", "holdout")
        if not part or not group or part in ids or split not in ("tune", "holdout"):
            raise ValueError("invalid id, group or split")
        ids.add(part)
        if splits.setdefault(group, split) != split:
            raise ValueError("same recording in multiple splits")
        video = "video" in sample
        if video == ("hud" in sample) or (not resolver and (not video or "replay" in sample)):
            raise ValueError("provide one input, and an index for HUD or replay")
        kind = "video" if video else "hud"
        mode = sample["replay"].get("source", "replay") if "replay" in sample else "off"
        if "replay" in sample and mode not in ("mock", "replay"):
            raise ValueError("unknown replay source")
        if "observed" in sample:
            observed[split].append(sample["observed"])
        path = (root / sample[kind]).resolve(strict=True)
        if not path.is_file():
            raise ValueError("expected local file")
        labels = [g["champion"] for g in sample["games"]] if video else sample["rows"]
        if not isinstance(labels, list) or (video and None in labels):
            raise ValueError("invalid labels")
        if any(h is not None and (not isinstance(h, str) or not h.isascii() or not h.isalnum())
               for h in labels):
            raise ValueError("expected Riot ID")
        labels = [hero.lower() if hero is not None else None for hero in labels]
        if resolver and any(h is not None and h not in resolver.names for h in labels):
            raise ValueError("unknown champion ID")
        counts = Counter(games=sum(h is not None for h in labels))
        timings = {}
        row = dict(id=part, group=group, quality=validate_vod_reason(sample.get("quality")),
                   counts=counts, seconds=timings)
        if video:
            validate_vod_timeline(sample["games"])
            validate_vod_timeline(sample.get("other", []))
            row["other_labels"] = [validate_vod_reason(x["label"]) for x in sample.get("other", [])]
        cpu, start = _cpu(), time.monotonic()
        if video:
            try:
                material, row["duration_sec"], degraded = _extract(path, part, workers, timings)
                counts["degraded"] = int(degraded)
            except (OSError, RuntimeError, ValueError) as exc:
                reason = "duration_probe_failed" if isinstance(exc, DurationProbeError) else type(exc).__name__
                material = Material(part, [], [], None, "", "failed", reason)
            timings["extract"] = time.monotonic() - start
            row["extraction"] = material.status
            row["timeline"] = material.timeline
            matches = _locate(sample, material, counts)
        else:
            if path.stat().st_size > MAX_HUD_JPEG_BYTES:
                raise ValueError("oversized HUD")
            indices = list(range(len(labels)))
            hud = icons.decode_hud(path.read_bytes(), len(labels))
            # Resolver needs intervals. These row positions never enter localization metrics.
            slots = [dict(start_sec=i, end_sec=i + 1, title=None) for i in indices]
            material = Material(part, slots, indices, hud, "", "ready", None)
            matches = {i: i for i in indices}
        row.update(status=material.status, reason=material.reason, hud_indices=material.indices,
                   matches=matches, truth=labels)
        if resolver:
            _recognize(sample, material, resolver, labels, matches, counts, row)
        timings["cpu"] = _cpu() - cpu
        timings["total"] = time.monotonic() - start
        digest = _digest(path)
        if digest in hashes or digest != sample.get("sha256", digest):
            raise ValueError("duplicate or changed media")
        hashes.add(digest)
        row["sha256"] = digest
        groups[f"{split}/{kind}/{mode}"].append(row)
    return dict(version=__version__, extractor=LOL_V2_POLICY.extractor_version, workers=workers,
                index=resolver.index.version if resolver else None,
                index_sha256=_digest(index) if index else None,
                process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                (1 if sys.platform == "darwin" else 1024),
                groups={k: _summary(v, "/video/" in k, bool(resolver)) for k, v in groups.items()},
                observed={k: _observed(v) for k, v in observed.items()}, samples=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    samples = parse_strict_json(args.manifest.read_bytes())
    print(json.dumps(evaluate(samples, args.manifest.parent, args.index, args.workers),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
