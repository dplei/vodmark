"""Tier 2 tests for VodMark stage 2B persistent center store (src/vodmark/store.py)."""

from __future__ import annotations

import base64
import io
import json
import sqlite3
import stat
import threading
import time
from datetime import timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vodmark import icons
from vodmark.resolve import Material, Resolver, parse_request
from vodmark.store import (
    CenterStore,
    StoreLockError,
    StoreStateError,
    VlmOutcome,
    VlmRequest,
    material_fingerprint,
    part_key,
)


@pytest.fixture
def index() -> icons.Index:
    pixels = np.random.default_rng(42).integers(0, 255, (3, 4, 8, 8, 3), dtype=np.uint8)
    return icons.Index("15.1.1", ["Sylas", "Jayce", "Jax"], ["塞拉斯", "杰斯", "贾克斯"], pixels)


@pytest.fixture
def resolver(index: icons.Index) -> Resolver:
    return Resolver(index)


def make_hud_b64(index: icons.Index, rows: tuple[int | None, ...], *, extra_exif: bytes = b"Exif\0\0SECRET_EXIF") -> str:
    hud = Image.new("RGB", (800, 200 * len(rows)))
    for pos, hero in enumerate(rows):
        if hero is not None:
            for i, tile in enumerate(index.icons[hero]):
                hud.paste(Image.fromarray(tile).resize((40, 40)), (320 + i * 50, 110 + pos * 200))
    buf = io.BytesIO()
    hud.save(buf, "JPEG", quality=85, exif=extra_exif)
    return base64.b64encode(buf.getvalue() + b"TRAILING_SECRET").decode("ascii")


def make_material(
    index: icons.Index,
    part_id: str = " p1 ",
    rows: tuple[int | None, ...] = (0, None),
    *,
    start_offset: int = 0,
    legacy: bool = False,
) -> Material:
    if legacy:
        req = {
            "part_id": part_id,
            "profile": "lol",
            "duration_sec": 0,
            "extraction": {
                "schema_version": "1.0",
                "game": "lol",
                "duration_sec": 0,
                "segments": [
                    {
                        "index": i + 1,
                        "start_sec": start_offset + i * 100,
                        "end_sec": start_offset + i * 100 + 95,
                    }
                    for i in range(len(rows))
                ],
                "hud_jpeg_base64": make_hud_b64(index, rows),
                "hud_strip_segment_indices": list(range(1, len(rows) + 1)),
            },
        }
    else:
        req = {
            "part_id": part_id,
            "profile": "lol",
            "duration_sec": 800,
            "extraction": {
                "version": 2,
                "status": "ready",
                "timeline": [
                    {
                        "start_sec": start_offset + i * 100,
                        "end_sec": start_offset + i * 100 + 95,
                        "title": "untrusted-title",
                        "continues_from_prev_part": i == 0,
                    }
                    for i in range(len(rows))
                ],
                "payload": {
                    "payload_version": 1,
                    "profile": "lol",
                    "extractor_version": "lol-1",
                    "duration_sec": 800,
                    "hud_jpeg_base64": make_hud_b64(index, rows),
                    "hud_timeline_indices": list(range(len(rows))),
                },
            },
        }
    return parse_request(json.dumps(req).encode("utf-8"))


class FakeClock:
    def __init__(self, wall: float = 1_700_000_000.0, mono: float = 100.0):
        self._lock = threading.Lock()
        self.wall = wall
        self.mono = mono

    def wall_time(self) -> float:
        with self._lock:
            return self.wall

    def mono_time(self) -> float:
        with self._lock:
            return self.mono

    def advance(self, seconds: float) -> None:
        with self._lock:
            self.wall += seconds
            self.mono += seconds


def model_json(*games: dict) -> str:
    return json.dumps({"games": list(games)}, ensure_ascii=False)


def jayce_outcome(model: str = "fake/vlm-1", prompt_version: str = "lol-v2-p1") -> VlmOutcome:
    return VlmOutcome(
        content=model_json({"index": 1, "is_lol": True, "champion_en": "Jayce", "champion_zh": "杰斯"}),
        http_status=200,
        prompt_tokens=120,
        completion_tokens=30,
        total_tokens=150,
        model=model,
        prompt_version=prompt_version,
    )


def test_private_dir_init_exclusivity_and_fail_closed(tmp_path: Path):
    data_dir = tmp_path / "center_state"
    store = CenterStore(data_dir, idle_cleanup_interval_sec=None)
    try:
        assert stat.S_IMODE(data_dir.stat().st_mode) == 0o700
        db_path = data_dir / "center.db"
        assert db_path.exists()
        assert stat.S_IMODE(db_path.stat().st_mode) == 0o600
        # Second instance in same process must fail closed on lock.
        with pytest.raises(StoreLockError):
            CenterStore(data_dir, idle_cleanup_interval_sec=None)
    finally:
        store.close()

    # Reopening valid state succeeds.
    store2 = CenterStore(data_dir, idle_cleanup_interval_sec=None)
    store2.close()

    # Corrupt DB must fail closed, never silently reinitialize.
    db_path = data_dir / "center.db"
    db_path.write_bytes(b"not a valid sqlite database at all")
    with pytest.raises(StoreStateError):
        CenterStore(data_dir, idle_cleanup_interval_sec=None)
    assert db_path.read_bytes() == b"not a valid sqlite database at all"

    # Missing DB when established state sentinel exists must fail closed.
    db_path.unlink()
    with pytest.raises(StoreStateError):
        CenterStore(data_dir, idle_cleanup_interval_sec=None)
    assert not db_path.exists()

    # Missing table / wrong schema_version must fail closed.
    bad_dir = tmp_path / "bad_schema"
    bad_dir.mkdir(mode=0o700)
    conn = sqlite3.connect(bad_dir / "center.db")
    conn.execute("CREATE TABLE unrelated (x INT)")
    conn.commit()
    conn.close()
    with pytest.raises(StoreStateError):
        CenterStore(bad_dir, idle_cleanup_interval_sec=None)


def test_key_hashing_fingerprint_replay_and_conflict(tmp_path: Path, index: icons.Index, resolver: Resolver):
    clock = FakeClock()
    calls = 0

    def fake_vlm(req: VlmRequest) -> VlmOutcome:
        nonlocal calls
        calls += 1
        assert req.rows == 1
        return jayce_outcome()

    with CenterStore(tmp_path / "state", wall_clock=clock.wall_time, mono_clock=clock.mono_time,
                     idle_cleanup_interval_sec=None) as store:
        mat1 = make_material(index, part_id="  part-secret-123  ", rows=(0, None))
        res1 = store.resolve(mat1, resolver, vlm=fake_vlm)
        assert res1["status"] == "completed"
        assert [t["title"] for t in res1["timeline"]] == ["塞拉斯", "杰斯"]
        assert calls == 1

        # Trimmed same part_id + same material replays without calling VLM or charging quota.
        mat_same = make_material(index, part_id="part-secret-123", rows=(0, None))
        assert part_key(mat1.part_id) == part_key(mat_same.part_id)
        assert material_fingerprint(mat1) == material_fingerprint(mat_same)
        res2 = store.resolve(mat_same, resolver, vlm=fake_vlm)
        assert res2 == res1
        assert calls == 1
        assert store.daily_usage()["requests"] == 1

        # Same part_id with different timeline -> failed/part_conflict, does not alter first record.
        mat_diff_tl = make_material(index, part_id="part-secret-123", rows=(0, None), start_offset=10)
        conflict1 = store.resolve(mat_diff_tl, resolver, vlm=fake_vlm)
        assert conflict1 == {"version": 2, "status": "failed", "reason": "part_conflict", "timeline": []}

        # Same part_id with different HUD pixels -> failed/part_conflict.
        mat_diff_hud = make_material(index, part_id="part-secret-123", rows=(1, None))
        conflict2 = store.resolve(mat_diff_hud, resolver, vlm=fake_vlm)
        assert conflict2 == {"version": 2, "status": "failed", "reason": "part_conflict", "timeline": []}
        assert calls == 1

        # Original record still replays intact.
        assert store.resolve(mat_same, resolver, vlm=fake_vlm) == res1

        # Legacy format works and replays too.
        mat_legacy = make_material(index, part_id="legacy-p1", rows=(0, None), legacy=True)
        res_leg = store.resolve(mat_legacy, resolver, vlm=fake_vlm)
        assert res_leg["status"] == "completed"
        assert calls == 2
        assert store.resolve(mat_legacy, resolver, vlm=fake_vlm) == res_leg
        assert calls == 2


def test_full_hits_disabled_and_zero_quota(tmp_path: Path, index: icons.Index, resolver: Resolver):
    clock = FakeClock()
    calls = 0

    def never_called(req: VlmRequest) -> VlmOutcome:
        nonlocal calls
        calls += 1
        return jayce_outcome()

    # Full icon hits: 0 VLM calls, 0 quota charged even when quota=0 and vlm=None.
    with CenterStore(tmp_path / "s1", daily_quota=0, wall_clock=clock.wall_time,
                     mono_clock=clock.mono_time, idle_cleanup_interval_sec=None) as store:
        mat_full = make_material(index, part_id="full-hit", rows=(0, 1))
        res = store.resolve(mat_full, resolver, vlm=None)
        assert res["status"] == "completed"
        assert [t["title"] for t in res["timeline"]] == ["塞拉斯", "杰斯"]
        assert store.daily_usage()["requests"] == 0

        # Missed row with daily_quota=0 -> quota exceeded, never calls VLM, preserves icon hit.
        mat_mixed = make_material(index, part_id="mixed-zero-quota", rows=(0, None))
        res_q = store.resolve(mat_mixed, resolver, vlm=never_called)
        assert (res_q["status"], res_q["reason"]) == ("partial", "vlm_quota_exceeded")
        assert [t["title"] for t in res_q["timeline"]] == ["塞拉斯", None]
        assert calls == 0
        assert store.daily_usage()["requests"] == 0

        # All misses with daily_quota=0 -> failed/vlm_quota_exceeded.
        mat_miss = make_material(index, part_id="all-miss-zero-quota", rows=(None,))
        res_m = store.resolve(mat_miss, resolver, vlm=never_called)
        assert res_m == {"version": 2, "status": "failed", "reason": "vlm_quota_exceeded", "timeline": []}
        assert calls == 0

    # Disabled VLM (vlm=None) with positive quota -> vlm_not_configured, 0 charge.
    with CenterStore(tmp_path / "s2", daily_quota=500, wall_clock=clock.wall_time,
                     mono_clock=clock.mono_time, idle_cleanup_interval_sec=None) as store:
        mat_mixed = make_material(index, part_id="mixed-disabled", rows=(0, None))
        res_d = store.resolve(mat_mixed, resolver, vlm=None)
        assert (res_d["status"], res_d["reason"]) == ("partial", "vlm_not_configured")
        assert [t["title"] for t in res_d["timeline"]] == ["塞拉斯", None]
        assert store.daily_usage()["requests"] == 0


def test_no_retry_no_refund_and_timezone_rollover(tmp_path: Path, index: icons.Index, resolver: Resolver):
    # 2026-01-01 23:59:50 UTC+08:00 == 2026-01-01 15:59:50 UTC
    import datetime as dt

    tz8 = timezone(timedelta(hours=8))
    start_ts = dt.datetime(2026, 1, 1, 23, 59, 50, tzinfo=tz8).timestamp()
    clock = FakeClock(wall=start_ts, mono=10.0)
    calls = 0

    def vlm_502(req: VlmRequest) -> VlmOutcome:
        nonlocal calls
        calls += 1
        return VlmOutcome(error="vlm_upstream_502", http_status=502)

    with CenterStore(tmp_path / "state", daily_quota=1, tz="UTC+08:00",
                     wall_clock=clock.wall_time, mono_clock=clock.mono_time,
                     idle_cleanup_interval_sec=None) as store:
        mat1 = make_material(index, part_id="p502", rows=(0, None))
        r1 = store.resolve(mat1, resolver, vlm=vlm_502)
        assert (r1["status"], r1["reason"]) == ("partial", "vlm_upstream_502")
        assert [t["title"] for t in r1["timeline"]] == ["塞拉斯", None]
        assert calls == 1
        assert store.daily_usage("2026-01-01")["requests"] == 1
        assert store.daily_usage("2026-01-01")["usage_unknown_count"] == 1

        # Replay of failed/partial 502 does not retry or refund.
        assert store.resolve(mat1, resolver, vlm=vlm_502) == r1
        assert calls == 1

        # Same day second part hits quota limit.
        mat2 = make_material(index, part_id="p_second_same_day", rows=(0, None))
        r2 = store.resolve(mat2, resolver, vlm=vlm_502)
        assert (r2["status"], r2["reason"]) == ("partial", "vlm_quota_exceeded")
        assert calls == 1

        # Advance 20 seconds -> crosses midnight in UTC+08:00 (still 2026-01-01 in UTC!).
        clock.advance(20.0)
        # Cross-day replay of p502 still replays durable result without re-calling VLM!
        assert store.resolve(mat1, resolver, vlm=vlm_502) == r1
        assert calls == 1

        # New part on 2026-01-02 gets fresh quota!
        mat3 = make_material(index, part_id="p_next_day", rows=(0, None))
        r3 = store.resolve(mat3, resolver, vlm=lambda req: jayce_outcome())
        assert r3["status"] == "completed"
        usage_day2 = store.daily_usage("2026-01-02")
        assert usage_day2["requests"] == 1
        assert usage_day2["prompt_tokens"] == 120
        assert usage_day2["completion_tokens"] == 30
        assert usage_day2["total_tokens"] == 150
        assert usage_day2["usage_unknown_count"] == 0


def test_concurrent_duplicates_deadline_wait_and_no_cross_key_blocking(
    tmp_path: Path, index: icons.Index, resolver: Resolver
):
    clock = FakeClock()
    entered_vlm = threading.Event()
    release_vlm = threading.Event()
    vlm_calls = 0
    vlm_lock = threading.Lock()

    def slow_vlm(req: VlmRequest) -> VlmOutcome:
        nonlocal vlm_calls
        with vlm_lock:
            vlm_calls += 1
        entered_vlm.set()
        release_vlm.wait(timeout=5.0)
        return jayce_outcome()

    with CenterStore(tmp_path / "state", daily_quota=10,
                     wall_clock=clock.wall_time, mono_clock=clock.mono_time,
                     idle_cleanup_interval_sec=None) as store:
        mat_a = make_material(index, part_id="dup-key", rows=(0, None))
        results: dict[str, dict] = {}

        def run_owner():
            results["owner"] = store.resolve(mat_a, resolver, vlm=slow_vlm, timeout_sec=30.0)

        def run_waiter_ok():
            results["waiter_ok"] = store.resolve(mat_a, resolver, vlm=slow_vlm, timeout_sec=30.0)

        def run_waiter_short():
            results["waiter_short"] = store.resolve(mat_a, resolver, vlm=slow_vlm, timeout_sec=0.05)

        t_owner = threading.Thread(target=run_owner)
        t_owner.start()
        assert entered_vlm.wait(timeout=5.0)

        # While Key A is blocked in VLM, Key B (different key) completes immediately (no cross-key blocking!).
        mat_b = make_material(index, part_id="other-key", rows=(0, 1))
        res_b = store.resolve(mat_b, resolver, vlm=slow_vlm, timeout_sec=5.0)
        assert res_b["status"] == "completed"

        # Start a duplicate waiter that stays until completion and one with a short deadline.
        t_ok = threading.Thread(target=run_waiter_ok)
        t_short = threading.Thread(target=run_waiter_short)
        t_ok.start()
        t_short.start()

        # Advance mono clock past short waiter's deadline while owner is still running.
        time.sleep(0.08)
        clock.advance(0.1)
        t_short.join(timeout=5.0)
        assert not t_short.is_alive()
        assert results["waiter_short"] == {
            "version": 2,
            "status": "failed",
            "reason": "resolve_in_progress",
            "timeline": [],
        }

        # Release owner -> owner and patient waiter both get completed result.
        release_vlm.set()
        t_owner.join(timeout=5.0)
        t_ok.join(timeout=5.0)
        assert results["owner"]["status"] == "completed"
        assert results["waiter_ok"] == results["owner"]
        assert vlm_calls == 1
        assert store.daily_usage()["requests"] == 1


def test_concurrent_last_quota_race(tmp_path: Path, index: icons.Index, resolver: Resolver):
    clock = FakeClock()
    barrier = threading.Barrier(5)
    vlm_calls = 0
    vlm_lock = threading.Lock()

    def counted_vlm(req: VlmRequest) -> VlmOutcome:
        nonlocal vlm_calls
        with vlm_lock:
            vlm_calls += 1
        return jayce_outcome()

    with CenterStore(tmp_path / "state", daily_quota=1,
                     wall_clock=clock.wall_time, mono_clock=clock.mono_time,
                     idle_cleanup_interval_sec=None) as store:
        results: list[dict] = [None] * 5  # type: ignore[list-item]

        def worker(i: int):
            mat = make_material(index, part_id=f"race-{i}", rows=(0, None))
            barrier.wait(timeout=5.0)
            results[i] = store.resolve(mat, resolver, vlm=counted_vlm)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        completed = [r for r in results if r["status"] == "completed"]
        quota_hit = [r for r in results if r["status"] == "partial" and r["reason"] == "vlm_quota_exceeded"]
        assert len(completed) == 1
        assert len(quota_hit) == 4
        assert vlm_calls == 1
        assert store.daily_usage()["requests"] == 1


def test_expiry_tombstone_eviction_idle_cleanup_and_pragmas(
    tmp_path: Path, index: icons.Index, resolver: Resolver
):
    clock = FakeClock()
    calls = 0

    def fake_vlm(req: VlmRequest) -> VlmOutcome:
        nonlocal calls
        calls += 1
        return jayce_outcome()

    # 1. Expiry + permanent tombstone + idle cleanup + PRAGMAs
    with CenterStore(
        tmp_path / "expiry_state",
        retention_sec=100,
        wall_clock=clock.wall_time,
        mono_clock=clock.mono_time,
        idle_cleanup_interval_sec=0.05,
    ) as store:
        mat = make_material(index, part_id="expiring-part", rows=(0, None))
        res = store.resolve(mat, resolver, vlm=fake_vlm)
        assert res["status"] == "completed"
        assert calls == 1

        # Verify SQLite PRAGMAs for secure delete, incremental auto_vacuum, bounded journal.
        assert store._conn is not None
        assert store._conn.execute("PRAGMA secure_delete").fetchone()[0] == 1
        assert store._conn.execute("PRAGMA journal_size_limit").fetchone()[0] > 0
        conn = sqlite3.connect(tmp_path / "expiry_state" / "center.db")
        try:
            assert conn.execute("PRAGMA auto_vacuum").fetchone()[0] == 2  # INCREMENTAL
            assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        finally:
            conn.close()

        # Advance past retention -> idle cleanup expires it and creates permanent tombstone.
        clock.advance(101.0)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and store.stats()["parts"] > 0:
            time.sleep(0.03)
        st = store.stats()
        assert st["parts"] == 0
        assert st["tombstones"] == 1
        assert st["freelist_count"] == 0

        # Expired part must NEVER replay or re-run or re-charge!
        res_exp = store.resolve(mat, resolver, vlm=fake_vlm)
        assert res_exp == {"version": 2, "status": "failed", "reason": "result_expired", "timeline": []}
        assert calls == 1

    # 2. Capacity eviction (oldest finished first) + in-flight accounting refuses new reservation
    with CenterStore(
        tmp_path / "evict_state",
        max_storage_bytes=120_000,
        wall_clock=clock.wall_time,
        mono_clock=clock.mono_time,
        idle_cleanup_interval_sec=None,
    ) as store:
        m1 = make_material(index, part_id="evict-1", rows=(0, 1))
        store.resolve(m1, resolver, vlm=None)
        size_one = store.stats()["stored_bytes"]
        assert size_one > 0

    # Set cap tight enough to hold ~1.5 records so 2nd record evicts 1st.
    cap = int(size_one * 1.5)
    with CenterStore(
        tmp_path / "evict_tight",
        max_storage_bytes=cap,
        wall_clock=clock.wall_time,
        mono_clock=clock.mono_time,
        idle_cleanup_interval_sec=None,
    ) as store:
        m1 = make_material(index, part_id="oldest-1", rows=(0, 1))
        m2 = make_material(index, part_id="newer-2", rows=(0, 1))
        assert store.resolve(m1, resolver, vlm=None)["status"] == "completed"
        clock.advance(1.0)
        assert store.resolve(m2, resolver, vlm=None)["status"] == "completed"
        assert store.stats()["stored_bytes"] <= cap
        # oldest-1 was evicted -> tombstoned -> result_expired
        assert store.resolve(m1, resolver, vlm=None)["reason"] == "result_expired"
        assert store.resolve(m2, resolver, vlm=None)["status"] == "completed"

    # In-flight accounting: cap too small for two simultaneous in-flight records refuses 2nd VLM reservation!
    with CenterStore(
        tmp_path / "inflight_measure",
        max_storage_bytes=120_000,
        wall_clock=clock.wall_time,
        mono_clock=clock.mono_time,
        idle_cleanup_interval_sec=None,
    ) as store:
        m_probe = make_material(index, part_id="inflight-probe", rows=(0, None))
        store.resolve(m_probe, resolver, vlm=lambda req: jayce_outcome())
        size_mixed = store.stats()["stored_bytes"]

    tight_inflight_cap = int(size_mixed * 1.5)
    entered = threading.Event()
    release = threading.Event()
    vlm_count = 0

    def hold_vlm(req: VlmRequest) -> VlmOutcome:
        nonlocal vlm_count
        vlm_count += 1
        entered.set()
        release.wait(timeout=5.0)
        return jayce_outcome()

    with CenterStore(
        tmp_path / "inflight_cap",
        max_storage_bytes=tight_inflight_cap,
        wall_clock=clock.wall_time,
        mono_clock=clock.mono_time,
        idle_cleanup_interval_sec=None,
    ) as store:
        m_a = make_material(index, part_id="inflight-a", rows=(0, None))
        m_b = make_material(index, part_id="inflight-b", rows=(0, None))
        out_a: dict = {}

        t = threading.Thread(target=lambda: out_a.update(store.resolve(m_a, resolver, vlm=hold_vlm)))
        t.start()
        assert entered.wait(timeout=5.0)

        # While inflight-a holds ~size_mixed bytes, inflight-b cannot reserve space -> must NOT dispatch VLM!
        res_b = store.resolve(m_b, resolver, vlm=hold_vlm)
        assert res_b["status"] in ("partial", "failed")
        assert res_b["reason"] == "internal_error"
        assert vlm_count == 1

        release.set()
        t.join(timeout=5.0)
        assert out_a["status"] == "completed"
        assert vlm_count == 1


def test_allowlisted_diagnostics_and_no_secret_or_raw_id_leak(
    tmp_path: Path, index: icons.Index, resolver: Resolver
):
    clock = FakeClock()
    raw_part_id = "RAW_PART_ID_DO_NOT_STORE_999"
    secret_model_text = "ARBITRARY_MODEL_PROSE_SECRET_TOKEN_XYZ"

    def bad_model(req: VlmRequest) -> VlmOutcome:
        return VlmOutcome(
            content=secret_model_text,
            http_status=200,
            model="openai/gpt-4o-mini",
            prompt_version="lol-v2-p1",
        )

    with CenterStore(tmp_path / "privacy", wall_clock=clock.wall_time,
                     mono_clock=clock.mono_time, idle_cleanup_interval_sec=None) as store:
        mat = make_material(index, part_id=raw_part_id, rows=(0, None))
        res = store.resolve(mat, resolver, vlm=bad_model)
        assert (res["status"], res["reason"]) == ("partial", "vlm_invalid_response")

        conn = sqlite3.connect(tmp_path / "privacy" / "center.db")
        try:
            row = conn.execute(
                "SELECT part_key, details_json, final_json, hud_jpeg, stored_bytes FROM parts"
            ).fetchone()
            assert row is not None
            pk, details_raw, final_raw, hud_blob, stored_bytes = row
            assert pk == part_key(raw_part_id)
            assert raw_part_id not in details_raw
            assert secret_model_text not in details_raw
            assert b"SECRET_EXIF" not in hud_blob
            assert b"TRAILING_SECRET" not in hud_blob
            assert stored_bytes == len(details_raw.encode("utf-8")) + len(final_raw.encode("utf-8")) + len(hud_blob)

            details = json.loads(details_raw)
            assert details["part_key"] == pk
            assert details["index_version"] == "15.1.1"
            assert details["extractor_version"] == "lol-1"
            assert details["hud_timeline_indices"] == [0, 1]
            assert details["remaining"] == [1]
            assert details["final_status"] == "partial"
            assert details["final_reason"] == "vlm_invalid_response"
            assert details["requests_charged"] == 1
            assert details["vlm_outcome"]["response_bytes"] == len(secret_model_text.encode("utf-8"))
            assert len(details["vlm_outcome"]["response_sha256"]) == 64
        finally:
            conn.close()

    # Check raw DB file bytes for zero leakage of raw part_id or raw model prose.
    raw_db = (tmp_path / "privacy" / "center.db").read_bytes()
    assert raw_part_id.encode("utf-8") not in raw_db
    assert secret_model_text.encode("utf-8") not in raw_db
    assert b"SECRET_EXIF" not in raw_db
    assert b"TRAILING_SECRET" not in raw_db


def test_storage_failure_injection_never_sends_vlm(tmp_path: Path, index: icons.Index, resolver: Resolver):
    clock = FakeClock()
    sent = 0

    def vlm_should_not_run(req: VlmRequest) -> VlmOutcome:
        nonlocal sent
        sent += 1
        return jayce_outcome()

    state_dir = tmp_path / "fail_inject"
    with CenterStore(state_dir, wall_clock=clock.wall_time,
                     mono_clock=clock.mono_time, idle_cleanup_interval_sec=None) as store:
        # Inject a SQLite failure specifically on reservation UPDATE.
        conn = sqlite3.connect(state_dir / "center.db")
        conn.execute(
            """
            CREATE TRIGGER fail_on_reserve
            BEFORE UPDATE OF state ON parts
            WHEN NEW.state = 'dispatch_reserved'
            BEGIN
                SELECT RAISE(ABORT, 'injected_storage_failure');
            END;
            """
        )
        conn.commit()
        conn.close()

        mat = make_material(index, part_id="fail-reserve-1", rows=(0, None))
        res = store.resolve(mat, resolver, vlm=vlm_should_not_run)
        assert sent == 0
        assert (res["status"], res["reason"]) == ("partial", "internal_error")
        assert [t["title"] for t in res["timeline"]] == ["塞拉斯", None]
        assert store.daily_usage()["requests"] == 0


def test_vlm_exceptions_no_hud_and_terminal_materials(tmp_path: Path, index: icons.Index, resolver: Resolver):
    clock = FakeClock()
    calls = 0

    def raise_timeout(req: VlmRequest) -> VlmOutcome:
        nonlocal calls
        calls += 1
        raise TimeoutError("upstream slow")

    def raise_runtime(req: VlmRequest) -> VlmOutcome:
        nonlocal calls
        calls += 1
        raise RuntimeError("socket reset")

    with CenterStore(tmp_path / "edge", daily_quota=10,
                     wall_clock=clock.wall_time, mono_clock=clock.mono_time,
                     idle_cleanup_interval_sec=None) as store:
        m_to = make_material(index, part_id="p-timeout", rows=(0, None))
        r_to = store.resolve(m_to, resolver, vlm=raise_timeout)
        assert (r_to["status"], r_to["reason"]) == ("partial", "vlm_timeout")
        assert [t["title"] for t in r_to["timeline"]] == ["塞拉斯", None]
        # Replay does not retry or refund.
        assert store.resolve(m_to, resolver, vlm=raise_timeout) == r_to
        assert calls == 1

        m_err = make_material(index, part_id="p-runtime", rows=(None,))
        r_err = store.resolve(m_err, resolver, vlm=raise_runtime)
        assert r_err == {"version": 2, "status": "failed", "reason": "vlm_outcome_unknown", "timeline": []}
        assert calls == 2
        assert store.daily_usage()["requests"] == 2
        assert store.daily_usage()["usage_unknown_count"] == 2

        # Terminal input (skipped) and no-HUD input consume 0 quota and replay cleanly.
        m_skip = parse_request(
            json.dumps(
                {
                    "part_id": "p-skipped",
                    "profile": "lol",
                    "duration_sec": 120,
                    "extraction": {
                        "version": 2,
                        "status": "skipped",
                        "reason": "duration_below_threshold",
                        "timeline": [],
                    },
                }
            ).encode("utf-8")
        )
        r_skip = store.resolve(m_skip, resolver, vlm=raise_timeout)
        assert r_skip == {
            "version": 2,
            "status": "skipped",
            "reason": "duration_below_threshold",
            "timeline": [],
        }
        assert store.resolve(m_skip, resolver, vlm=raise_timeout) == r_skip
        assert calls == 2
        assert store.daily_usage()["requests"] == 2


# ---------------------------------------------------------------------------
# Stage 2B targeted repair tests (A, B, C, D)
# ---------------------------------------------------------------------------


def _make_skipped_material(part_id: str) -> Material:
    return parse_request(
        json.dumps(
            {
                "part_id": part_id,
                "profile": "lol",
                "duration_sec": 120,
                "extraction": {
                    "version": 2,
                    "status": "skipped",
                    "reason": "duration_below_threshold",
                    "timeline": [],
                },
            }
        ).encode("utf-8")
    )


def test_repair_a_tiny_cap_no_hud_skipped_enforces_cap_and_preserves_unrelated_finals(
    tmp_path: Path, index: icons.Index, resolver: Resolver
):
    clock = FakeClock()

    # Repro: cap=50 with no-HUD skipped material must never exceed cap (no 691-byte write).
    with CenterStore(
        tmp_path / "tiny_cap",
        max_storage_bytes=50,
        wall_clock=clock.wall_time,
        mono_clock=clock.mono_time,
        idle_cleanup_interval_sec=None,
    ) as store:
        m_skip = _make_skipped_material("tiny-skip-1")
        res = store.resolve(m_skip, resolver, vlm=None)
        assert res == {
            "version": 2,
            "status": "skipped",
            "reason": "duration_below_threshold",
            "timeline": [],
        }
        st = store.stats()
        assert st["stored_bytes"] <= 50
        assert st["parts"] == 0
        assert st["tombstones"] == 1
        # Tombstoned part replays as result_expired rather than re-running.
        assert store.resolve(m_skip, resolver, vlm=None)["reason"] == "result_expired"

    # Never discard unrelated finals for an impossible-to-fit record.
    with CenterStore(
        tmp_path / "measure_skip",
        max_storage_bytes=100_000,
        wall_clock=clock.wall_time,
        mono_clock=clock.mono_time,
        idle_cleanup_interval_sec=None,
    ) as store:
        store.resolve(_make_skipped_material("m0"), resolver, vlm=None)
        skip_bytes = store.stats()["stored_bytes"]

    # Cap fits one skipped record, but cannot fit a record with a large HUD.
    cap_small = skip_bytes + 50
    with CenterStore(
        tmp_path / "preserve_unrelated",
        max_storage_bytes=cap_small,
        wall_clock=clock.wall_time,
        mono_clock=clock.mono_time,
        idle_cleanup_interval_sec=None,
    ) as store:
        m_keep = _make_skipped_material("keep-me")
        r_keep = store.resolve(m_keep, resolver, vlm=None)
        assert r_keep["status"] == "skipped"
        assert store.stats()["parts"] == 1

        # Large HUD record is impossible to fit even if keep-me were evicted.
        vlm_calls = 0

        def never_vlm(req: VlmRequest) -> VlmOutcome:
            nonlocal vlm_calls
            vlm_calls += 1
            return jayce_outcome()

        m_huge = make_material(index, part_id="huge-hud", rows=(0, None))
        r_huge = store.resolve(m_huge, resolver, vlm=never_vlm)
        assert r_huge["status"] == "failed"
        assert r_huge["reason"] == "internal_error"
        assert vlm_calls == 0
        assert store.stats()["stored_bytes"] <= cap_small
        # Unrelated final keep-me must still be intact and replayable!
        assert store.stats()["parts"] == 1
        assert store.resolve(m_keep, resolver, vlm=None) == r_keep


def test_repair_a_cap_pressure_drops_optional_data_and_tombstones_charged_growth(
    tmp_path: Path, index: icons.Index, resolver: Resolver
):
    clock = FakeClock()

    # 1. Cap allows terminal final_json (~100B) but NOT full details (~600B) -> drops optional details, preserves replay.
    with CenterStore(
        tmp_path / "drop_details",
        max_storage_bytes=150,
        wall_clock=clock.wall_time,
        mono_clock=clock.mono_time,
        idle_cleanup_interval_sec=None,
    ) as store:
        m_skip = _make_skipped_material("replay-under-pressure")
        r1 = store.resolve(m_skip, resolver, vlm=None)
        assert r1["status"] == "skipped"
        assert store.stats()["stored_bytes"] <= 150
        assert store.stats()["parts"] == 1
        # Replay still returns exact terminal response.
        assert store.resolve(m_skip, resolver, vlm=None) == r1

    # 2. Charged record whose final grows beyond cap during concurrent inflight pressure
    #    must stay <= cap, account usage, and tombstone without re-sending if terminal cannot fit.
    with CenterStore(
        tmp_path / "measure_mixed",
        max_storage_bytes=200_000,
        wall_clock=clock.wall_time,
        mono_clock=clock.mono_time,
        idle_cleanup_interval_sec=None,
    ) as store:
        store.resolve(make_material(index, part_id="probe", rows=(0, None)), resolver, vlm=lambda _: jayce_outcome())
        mixed_size = store.stats()["stored_bytes"]

    # Startup recovery with tightened cap=50 on a dispatch_reserved row must enforce cap and tombstone.
    state_dir = tmp_path / "restart_tight_cap"
    vlm_calls = 0

    with CenterStore(
        state_dir,
        max_storage_bytes=mixed_size * 4,
        wall_clock=clock.wall_time,
        mono_clock=clock.mono_time,
        idle_cleanup_interval_sec=None,
    ) as store:
        # Inject failure on final commit to leave a real dispatch_reserved row in DB.
        conn = sqlite3.connect(state_dir / "center.db")
        conn.execute(
            """
            CREATE TRIGGER fail_final_once
            BEFORE UPDATE OF state ON parts
            WHEN NEW.state = 'final'
            BEGIN
                SELECT RAISE(ABORT, 'block_final');
            END;
            """
        )
        conn.commit()
        conn.close()

        def count_vlm(req: VlmRequest) -> VlmOutcome:
            nonlocal vlm_calls
            vlm_calls += 1
            return jayce_outcome()

        mat = make_material(index, part_id="charged-restart", rows=(0, None))
        r_fail = store.resolve(mat, resolver, vlm=count_vlm)
        assert (r_fail["status"], r_fail["reason"]) == ("partial", "internal_error")
        assert vlm_calls == 1

    conn = sqlite3.connect(state_dir / "center.db")
    conn.execute("DROP TRIGGER fail_final_once")
    conn.commit()
    conn.close()

    # Reopen with tiny cap=50 -> startup recovery must NOT exceed 50 bytes, must tombstone and account usage.
    with CenterStore(
        state_dir,
        max_storage_bytes=50,
        wall_clock=clock.wall_time,
        mono_clock=clock.mono_time,
        idle_cleanup_interval_sec=None,
    ) as store:
        st = store.stats()
        assert st["stored_bytes"] <= 50
        assert st["parts"] == 0
        assert st["tombstones"] == 1
        usage = store.daily_usage()
        assert usage["requests"] == 1
        assert usage["usage_unknown_count"] == 1
        # Never resend!
        assert store.resolve(mat, resolver, vlm=lambda _: (_ for _ in ()).throw(AssertionError("must not resend")))[
            "reason"
        ] == "result_expired"


def test_repair_b_deadlines_before_during_and_after_reservation(
    tmp_path: Path, index: icons.Index, resolver: Resolver
):
    clock = FakeClock(wall=1_700_000_000.0, mono=100.0)
    calls = 0
    seen_deadlines: list[float] = []

    def tracking_vlm(req: VlmRequest) -> VlmOutcome:
        nonlocal calls
        calls += 1
        seen_deadlines.append(req.deadline_monotonic)
        return jayce_outcome()

    with CenterStore(
        tmp_path / "deadlines",
        daily_quota=10,
        wall_clock=clock.wall_time,
        mono_clock=clock.mono_time,
        idle_cleanup_interval_sec=None,
    ) as store:
        # 1. timeout_sec=1, persist_margin_sec=2 -> expired before reservation:
        #    commit vlm_timeout terminal with existing hits, 0 charges, 0 sends, durable replay.
        m1 = make_material(index, part_id="dl-expired-before", rows=(0, None))
        r1 = store.resolve(m1, resolver, vlm=tracking_vlm, timeout_sec=1.0, persist_margin_sec=2.0)
        assert (r1["status"], r1["reason"]) == ("partial", "vlm_timeout")
        assert [t["title"] for t in r1["timeline"]] == ["塞拉斯", None]
        assert calls == 0
        assert store.daily_usage()["requests"] == 0
        # Durable replay even if caller retries with generous timeout.
        assert store.resolve(m1, resolver, vlm=tracking_vlm, timeout_sec=50.0) == r1
        assert calls == 0
        assert store.daily_usage()["requests"] == 0

        # 2. Clock advances while waiting on DB lock before reservation commits:
        #    rechecked inside reservation -> commit vlm_timeout, 0 charges, 0 sends.
        m2 = make_material(index, part_id="dl-db-wait", rows=(0, None))
        orig_try_reserve = store._try_reserve_dispatch
        entered_reserve = threading.Event()
        release_db = threading.Event()

        def hooked_reserve(*args, **kwargs):
            entered_reserve.set()
            release_db.wait(timeout=5.0)
            return orig_try_reserve(*args, **kwargs)

        store._try_reserve_dispatch = hooked_reserve  # type: ignore[method-assign]
        res2_box: dict = {}

        def run_m2():
            res2_box["res"] = store.resolve(m2, resolver, vlm=tracking_vlm, timeout_sec=5.0, persist_margin_sec=2.0)

        t2 = threading.Thread(target=run_m2)
        t2.start()
        assert entered_reserve.wait(timeout=5.0)
        # Advance clock past vlm_deadline (100 + 3 = 103), still < deadline (105).
        clock.advance(3.5)
        release_db.set()
        t2.join(timeout=5.0)
        store._try_reserve_dispatch = orig_try_reserve  # type: ignore[method-assign]

        r2 = res2_box["res"]
        assert (r2["status"], r2["reason"]) == ("partial", "vlm_timeout")
        assert [t["title"] for t in r2["timeline"]] == ["塞拉斯", None]
        assert calls == 0
        assert store.daily_usage()["requests"] == 0
        assert store.resolve(m2, resolver, vlm=tracking_vlm, timeout_sec=50.0) == r2
        assert calls == 0

        # 3. Clock advances AFTER durable reservation, right before callback:
        #    must NOT refund, must NOT invoke callback, must settle vlm_outcome_unknown with hits.
        m3 = make_material(index, part_id="dl-after-reserve", rows=(0, None))

        def reserve_then_expire(*args, **kwargs):
            out = orig_try_reserve(*args, **kwargs)
            clock.advance(4.0)  # Past vlm_deadline after reservation committed
            return out

        store._try_reserve_dispatch = reserve_then_expire  # type: ignore[method-assign]
        try:
            r3 = store.resolve(m3, resolver, vlm=tracking_vlm, timeout_sec=5.0, persist_margin_sec=2.0)
        finally:
            store._try_reserve_dispatch = orig_try_reserve  # type: ignore[method-assign]

        assert (r3["status"], r3["reason"]) == ("partial", "vlm_outcome_unknown")
        assert [t["title"] for t in r3["timeline"]] == ["塞拉斯", None]
        assert calls == 0
        assert store.daily_usage()["requests"] == 1
        assert store.daily_usage()["usage_unknown_count"] == 1
        assert store.resolve(m3, resolver, vlm=tracking_vlm, timeout_sec=50.0) == r3
        assert calls == 0

        # 4. Positive-time control: sufficient budget invokes callback with valid future deadline.
        m4 = make_material(index, part_id="dl-ok", rows=(0, None))
        start_before = clock.mono_time()
        r4 = store.resolve(m4, resolver, vlm=tracking_vlm, timeout_sec=10.0, persist_margin_sec=2.0)
        assert r4["status"] == "completed"
        assert calls == 1
        assert seen_deadlines == [start_before + 8.0]
        assert seen_deadlines[0] > start_before


def test_repair_c_oversized_tokens_rollback_hygiene_and_transient_sqlite_full(
    tmp_path: Path, index: icons.Index, resolver: Resolver
):
    clock = FakeClock()

    # 1. Oversized token integer (2**70) must not raise OverflowError, leave dangling tx, or poison store.
    state_dir = tmp_path / "oversized_tokens"
    with CenterStore(
        state_dir,
        daily_quota=10,
        wall_clock=clock.wall_time,
        mono_clock=clock.mono_time,
        idle_cleanup_interval_sec=None,
    ) as store:
        m_big = make_material(index, part_id="big-tokens", rows=(0, None))
        r_big = store.resolve(
            m_big,
            resolver,
            vlm=lambda _: VlmOutcome(total_tokens=2**70, error="vlm_upstream_error"),
        )
        assert (r_big["status"], r_big["reason"]) == ("partial", "vlm_upstream_error")
        assert [t["title"] for t in r_big["timeline"]] == ["塞拉斯", None]
        assert store._conn is not None and not store._conn.in_transaction
        assert store.stats()["healthy"] is True
        usage = store.daily_usage()
        assert usage["requests"] == 1
        assert usage["total_tokens"] == 0
        assert usage["usage_unknown_count"] == 1

        # Unrelated follow-up request must succeed cleanly.
        m_next = make_material(index, part_id="after-big-tokens", rows=(0, None))
        r_next = store.resolve(m_next, resolver, vlm=lambda _: jayce_outcome())
        assert r_next["status"] == "completed"

    # Restart and replay both parts cleanly.
    with CenterStore(
        state_dir,
        daily_quota=10,
        wall_clock=clock.wall_time,
        mono_clock=clock.mono_time,
        idle_cleanup_interval_sec=None,
    ) as store:
        assert store.resolve(m_big, resolver, vlm=None) == r_big
        assert store.resolve(m_next, resolver, vlm=None) == r_next

    # 2. Transient SQLITE_FULL via PRAGMA max_page_count on claim must NOT poison healthy DB forever.
    full_dir = tmp_path / "sqlite_full"
    with CenterStore(
        full_dir,
        daily_quota=10,
        wall_clock=clock.wall_time,
        mono_clock=clock.mono_time,
        idle_cleanup_interval_sec=None,
    ) as store:
        assert store._conn is not None
        cur_pages = store._conn.execute("PRAGMA page_count").fetchone()[0]
        orig_max = store._conn.execute("PRAGMA max_page_count").fetchone()[0]
        store._conn.execute(f"PRAGMA max_page_count = {cur_pages}")

        m_full = make_material(index, part_id="hit-sqlite-full", rows=(0, None))
        vlm_calls = 0

        def vlm_cb(req: VlmRequest) -> VlmOutcome:
            nonlocal vlm_calls
            vlm_calls += 1
            return jayce_outcome()

        r_full = store.resolve(m_full, resolver, vlm=vlm_cb)
        assert r_full == {"version": 2, "status": "failed", "reason": "internal_error", "timeline": []}
        assert vlm_calls == 0
        assert store.stats()["healthy"] is True
        assert not store._conn.in_transaction
        assert part_key(m_full.part_id) not in store._waiters

        # Relieve disk-full limit -> store recovers and processes + replays cleanly.
        store._conn.execute(f"PRAGMA max_page_count = {orig_max}")
        r_ok = store.resolve(m_full, resolver, vlm=vlm_cb)
        assert r_ok["status"] == "completed"
        assert vlm_calls == 1
        assert store.resolve(m_full, resolver, vlm=vlm_cb) == r_ok
        assert vlm_calls == 1

    # 3. Post-send storage failure leaves safe reserved checkpoint, no duplicate call,
    #    confirmed hits preserved, and follow-up recovers without orphan wait.
    post_dir = tmp_path / "post_send_fail"
    post_calls = 0

    def post_vlm(req: VlmRequest) -> VlmOutcome:
        nonlocal post_calls
        post_calls += 1
        return jayce_outcome()

    with CenterStore(
        post_dir,
        daily_quota=10,
        wall_clock=clock.wall_time,
        idle_cleanup_interval_sec=None,
    ) as store:
        conn = sqlite3.connect(post_dir / "center.db")
        conn.execute(
            """
            CREATE TRIGGER fail_post_send_final
            BEFORE UPDATE OF state ON parts
            WHEN NEW.state = 'final'
            BEGIN
                SELECT RAISE(ABORT, 'disk_err_post_send');
            END;
            """
        )
        conn.commit()
        conn.close()

        m_post = make_material(index, part_id="post-send-1", rows=(0, None))
        r_err = store.resolve(m_post, resolver, vlm=post_vlm)
        assert (r_err["status"], r_err["reason"]) == ("partial", "internal_error")
        assert [t["title"] for t in r_err["timeline"]] == ["塞拉斯", None]
        assert post_calls == 1
        assert store._conn is not None and not store._conn.in_transaction
        assert part_key(m_post.part_id) not in store._waiters

        # Relieve storage error: follow-up request must recover confirmed checkpoint promptly without re-sending!
        conn = sqlite3.connect(post_dir / "center.db")
        conn.execute("DROP TRIGGER fail_post_send_final")
        conn.commit()
        conn.close()

        t0 = time.monotonic()
        r_rec = store.resolve(m_post, resolver, vlm=post_vlm, timeout_sec=1.5)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.8
        assert (r_rec["status"], r_rec["reason"]) == ("partial", "vlm_outcome_unknown")
        assert [t["title"] for t in r_rec["timeline"]] == ["塞拉斯", None]
        assert post_calls == 1
        assert store.daily_usage()["requests"] == 1
        assert store.daily_usage()["usage_unknown_count"] == 1
        # Subsequent replay returns exact recovered result.
        assert store.resolve(m_post, resolver, vlm=post_vlm) == r_rec
        assert post_calls == 1


def test_repair_d_waiter_generation_race_prompt_wakeup_and_no_duplicates(
    tmp_path: Path, index: icons.Index, resolver: Resolver
):
    clock = FakeClock()

    with CenterStore(
        tmp_path / "waiter_race",
        daily_quota=10,
        wall_clock=clock.wall_time,
        idle_cleanup_interval_sec=None,
    ) as store:
        mat = make_material(index, part_id="race-gen-key", rows=(0, None))
        pk = part_key(mat.part_id)

        # Deterministic S3 race:
        # 1) Owner A claims pk, hits reservation failure, deletes unreserved claim,
        #    and pauses BEFORE _release_waiter(pk, waiter_A).
        # 2) Owner B claims pk (must get fresh waiter_B, NOT reuse waiter_A) and enters slow VLM.
        # 3) Owner A resumes _release_waiter(pk, waiter_A) (must NOT delete waiter_B).
        # 4) Duplicate C arrives while B is in VLM (must attach to waiter_B, NOT orphan waiter).
        # 5) Owner B completes VLM -> Duplicate C must wake up PROMPTLY (not sleep entire deadline).
        a_deleted = threading.Event()
        allow_a_release = threading.Event()
        b_in_vlm = threading.Event()
        allow_b_finish = threading.Event()

        orig_delete = store._delete_unreserved_claim
        orig_release = store._release_waiter
        orig_reserve = store._try_reserve_dispatch

        first_reserve = True
        reserve_lock = threading.Lock()

        def flaky_reserve(*args, **kwargs):
            nonlocal first_reserve
            with reserve_lock:
                is_first = first_reserve
                first_reserve = False
            if is_first:
                return "no_space", None
            return orig_reserve(*args, **kwargs)

        first_release = True
        release_lock = threading.Lock()

        def hooked_delete(key: str) -> None:
            orig_delete(key)
            if key == pk:
                a_deleted.set()

        def hooked_release(key: str, waiter) -> None:
            nonlocal first_release
            is_first = False
            with release_lock:
                if key == pk and first_release:
                    first_release = False
                    is_first = True
            if is_first:
                allow_a_release.wait(timeout=5.0)
            orig_release(key, waiter)

        store._try_reserve_dispatch = flaky_reserve  # type: ignore[method-assign]
        store._delete_unreserved_claim = hooked_delete  # type: ignore[method-assign]
        store._release_waiter = hooked_release  # type: ignore[method-assign]

        vlm_calls = 0
        vlm_lock = threading.Lock()

        def slow_vlm(req: VlmRequest) -> VlmOutcome:
            nonlocal vlm_calls
            with vlm_lock:
                vlm_calls += 1
            b_in_vlm.set()
            allow_b_finish.wait(timeout=5.0)
            return jayce_outcome()

        results: dict[str, dict] = {}
        c_elapsed: list[float] = []

        t_a = threading.Thread(target=lambda: results.__setitem__("A", store.resolve(mat, resolver, vlm=slow_vlm)))
        t_a.start()
        assert a_deleted.wait(timeout=5.0)

        # Now A has deleted its unreserved claim, but has NOT released waiter_A yet.
        t_b = threading.Thread(
            target=lambda: results.__setitem__("B", store.resolve(mat, resolver, vlm=slow_vlm, timeout_sec=30.0))
        )
        t_b.start()
        assert b_in_vlm.wait(timeout=5.0)

        # Let A release waiter_A while B is still in VLM.
        allow_a_release.set()
        t_a.join(timeout=5.0)
        assert not t_a.is_alive()

        # Start Duplicate C with a 1.5s deadline while B is still in VLM.
        def run_c():
            t0 = time.monotonic()
            results["C"] = store.resolve(mat, resolver, vlm=slow_vlm, timeout_sec=1.5)
            c_elapsed.append(time.monotonic() - t0)

        t_c = threading.Thread(target=run_c)
        t_c.start()
        time.sleep(0.05)

        # Finish B -> C must wake up promptly (< 0.8s, not sleep 1.5s!).
        allow_b_finish.set()
        t_b.join(timeout=5.0)
        t_c.join(timeout=5.0)
        assert not t_b.is_alive()
        assert not t_c.is_alive()

        assert results["B"]["status"] == "completed"
        assert results["C"] == results["B"]
        assert c_elapsed and c_elapsed[0] < 0.8
        assert vlm_calls == 1
        assert store.daily_usage()["requests"] == 1
        assert pk not in store._waiters




def test_midnight_during_reservation_lock_wait(tmp_path, index, resolver):
    import datetime as dt

    clock = FakeClock(dt.datetime.fromisoformat("2026-01-01T23:59:59+08:00").timestamp())
    calls = []
    with CenterStore(tmp_path / "db", daily_quota=1, wall_clock=clock.wall_time,
                     mono_clock=clock.mono_time, idle_cleanup_interval_sec=None) as store:
        begins = 0

        def cross_midnight(sql):
            nonlocal begins
            if sql == "BEGIN IMMEDIATE":
                begins += 1
                if begins == 2:  # reservation transaction, after the initial claim
                    clock.advance(2)

        store._conn.set_trace_callback(cross_midnight)

        def send(req):
            calls.append(clock.wall_time())
            return jayce_outcome()

        assert store.resolve(make_material(index, "first"), resolver, vlm=send)["status"] == "completed"
        second = store.resolve(make_material(index, "second"), resolver, vlm=send)
        assert len(calls) == 1
        assert second["reason"] == "vlm_quota_exceeded"
        assert store.daily_usage("2026-01-01")["requests"] == 0
        assert store.daily_usage("2026-01-02")["requests"] == 1


@pytest.mark.parametrize("route", ["cleanup", "lookup", "restart"])
def test_expired_orphan_checkpoint_never_replays(tmp_path, index, resolver, route):
    clock = FakeClock()
    mat = make_material(index)
    calls = []

    def send(req):
        calls.append(req.rows)
        return jayce_outcome()

    def open_store():
        return CenterStore(tmp_path / "db", wall_clock=clock.wall_time, idle_cleanup_interval_sec=None)

    with open_store() as store:
        day = store._day_key(clock.wall_time())
        store._conn.execute("""CREATE TRIGGER abort_final BEFORE UPDATE ON parts
            WHEN NEW.state='final' BEGIN SELECT RAISE(ABORT, 'failure'); END""")
        assert store.resolve(mat, resolver, vlm=send)["reason"] == "internal_error"
        store._conn.execute("DROP TRIGGER abort_final")
        clock.advance(14 * 86400)
        if route == "cleanup":
            assert store.cleanup()["expired"] == 1
        if route != "restart":
            assert store.resolve(mat, resolver, vlm=send)["reason"] == "result_expired"
    with open_store() as store:
        assert store.resolve(mat, resolver, vlm=send)["reason"] == "result_expired"
        assert store.stats()["parts"] == 0
        assert store.daily_usage(day)["usage_unknown_count"] == 1
        assert calls == [1]


def test_waiter_reclaims_unreserved_orphan(tmp_path, index, resolver, monkeypatch):
    mat = make_material(index)
    with CenterStore(tmp_path / "db") as store:
        pk = part_key(mat.part_id)
        _, _, owner = store._claim_or_lookup(pk, material_fingerprint(mat), None)
        wait = store._wait_for_owner

        def release_before_wait(*args):
            # Owner exited without deleting its uncharged claim.
            store._release_waiter(pk, owner)
            return wait(*args)

        monkeypatch.setattr(store, "_wait_for_owner", release_before_wait)
        result = store.resolve(mat, resolver, vlm=lambda req: jayce_outcome())
        assert result["status"] == "completed"
        assert store.daily_usage()["requests"] == 1
        assert not store._waiters
