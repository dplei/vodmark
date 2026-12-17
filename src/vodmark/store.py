"""Persistent SQLite state store for VodMark v2 center (Stage 2B).

Enforces single-instance directory exclusivity, fail-closed state checks,
SHA-256 part_id deduplication, canonical material conflict detection,
deadline-aware duplicate waiting, daily timezone-aware quota reservation
before single VLM dispatch, crash recovery, fixed 14d / 500 MiB retention
with permanent digest tombstones, and allowlisted §9.4 diagnostics.
"""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import math
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from PIL import Image

from vodmark.contract import (
    VOD_CONTRACT_VERSION,
    validate_vod_reason,
    validate_vod_timeline,
)
from vodmark.resolve import Material, Resolution, Resolver

DEFAULT_DAILY_QUOTA = 500
DEFAULT_TIMEZONE = "UTC+08:00"
DEFAULT_RETENTION_SEC = 14 * 24 * 3600
DEFAULT_MAX_STORAGE_BYTES = 500 * 1024 * 1024
DEFAULT_JOURNAL_SIZE_LIMIT = 64 * 1024 * 1024
RESOLVER_VERSION = "lol-v2-1"

_SCHEMA_VERSION = "1"
_REQUIRED_TABLES = frozenset({"store_meta", "parts", "part_tombstones", "daily_usage"})
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9_.:/-]{1,64}\Z")
_OFFSET_TZ_RE = re.compile(r"^(?:UTC)?([+-])(\d{1,2})(?::?(\d{2}))?\Z", re.IGNORECASE)
_MAX_TOKEN_COUNT = 1_000_000_000
_TRANSIENT_SQLITE_CODES = frozenset(
    code
    for name in ("SQLITE_FULL", "SQLITE_BUSY", "SQLITE_LOCKED")
    if (code := getattr(sqlite3, name, None)) is not None
)
_ALLOWED_DECISIONS = frozenset(
    {
        "accepted",
        "non_lol_rejected",
        "vlm_invalid_row",
        "vlm_unknown_id",
        "vlm_zh_untrusted",
        "vlm_name_mismatch",
    }
)

_ACTIVE_DIRS_LOCK = threading.Lock()
_ACTIVE_DIRS: set[Path] = set()


class StoreError(RuntimeError):
    """Base error for persistent center store failures."""


class StoreLockError(StoreError):
    """Raised when another instance already holds the exclusive data directory lock."""


class StoreStateError(StoreError):
    """Raised when established store state is corrupt, missing, or invalid (fail closed)."""


@dataclass(frozen=True)
class VlmRequest:
    """Sanitized, single-shot VLM request passed to the Stage 2C callback."""

    jpeg: bytes
    rows: int
    deadline_monotonic: float


@dataclass(frozen=True)
class VlmOutcome:
    """Bounded outcome returned by a single-shot VLM callback."""

    content: str | None = None
    error: str | None = None
    http_status: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    model: str | None = None
    prompt_version: str | None = None


VlmCallback = Callable[[VlmRequest], VlmOutcome]


def part_key(part_id: str) -> str:
    """Compute irreversible SHA-256 hex digest of trimmed part_id."""
    if not isinstance(part_id, str) or not part_id.strip():
        raise ValueError("part_id must be a non-empty string")
    return hashlib.sha256(part_id.strip().encode("utf-8")).hexdigest()


def material_fingerprint(material: Material) -> str:
    """Compute canonical SHA-256 fingerprint of validated Material including HUD RGB pixels."""
    if material.hud is not None:
        rgb = material.hud.convert("RGB")
        hud_sig: dict[str, Any] | None = {
            "width": rgb.width,
            "height": rgb.height,
            "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
        }
    else:
        hud_sig = None

    canonical = {
        "status": material.status,
        "reason": material.reason,
        "extractor_version": material.extractor_version,
        "timeline": [
            {
                "start_sec": float(item["start_sec"]),
                "end_sec": float(item["end_sec"]),
                "continues_from_prev_part": bool(item.get("continues_from_prev_part", False)),
                "continues_to_next_part": bool(item.get("continues_to_next_part", False)),
            }
            for item in material.timeline
        ],
        "indices": [int(i) for i in material.indices],
        "hud": hud_sig,
    }
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def parse_timezone(spec: str | tzinfo) -> tzinfo:
    """Parse a trusted timezone specification (e.g. 'UTC+08:00', 'UTC', 'Asia/Shanghai')."""
    if isinstance(spec, tzinfo):
        return spec
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("timezone must be a non-empty string or tzinfo")
    text = spec.strip()
    if text.upper() in ("UTC", "Z"):
        return timezone.utc
    match = _OFFSET_TZ_RE.match(text)
    if match:
        sign = 1 if match.group(1) == "+" else -1
        hours = int(match.group(2))
        minutes = int(match.group(3) or "0")
        if hours > 14 or minutes >= 60 or (hours == 14 and minutes > 0):
            raise ValueError(f"timezone offset out of range: {spec!r}")
        return timezone(timedelta(minutes=sign * (hours * 60 + minutes)))
    try:
        return ZoneInfo(text)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"unknown timezone: {spec!r}") from exc


def _encode_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _utf8_len(text: str | None) -> int:
    return len(text.encode("utf-8")) if text is not None else 0


def _encode_clean_hud(hud: Image.Image | None) -> bytes | None:
    """Re-encode RGB pixels to a fresh metadata-stripped JPEG."""
    if hud is None:
        return None
    rgb = hud.convert("RGB")
    rgb.info.clear()
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _sanitize_model_id(raw: str | None) -> str | None:
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s or "://" in s or ".." in s or s.startswith("/") or not _MODEL_ID_RE.match(s):
        return None
    return s


def _sanitize_code(raw: str | None) -> str | None:
    if raw is None:
        return None
    try:
        return validate_vod_reason(raw)
    except ValueError:
        return None


def _sanitize_nonneg_int(val: Any) -> int | None:
    if type(val) is int and 0 <= val <= _MAX_TOKEN_COUNT:
        return val
    return None


def _sanitize_tokens(outcome: VlmOutcome | None) -> tuple[int | None, int | None, int | None, bool]:
    if outcome is None:
        return None, None, None, False
    raws = (outcome.prompt_tokens, outcome.completion_tokens, outcome.total_tokens)
    cleaned = tuple(_sanitize_nonneg_int(v) for v in raws)
    if any(raw is not None and clean is None for raw, clean in zip(raws, cleaned)):
        return None, None, None, False
    pt, ct, tt = cleaned
    return pt, ct, tt, (pt is not None or ct is not None or tt is not None)


def _is_transient_sqlite_error(exc: sqlite3.Error) -> bool:
    code = getattr(exc, "sqlite_errorcode", None)
    if isinstance(code, int):
        return (code & 0xFF) in _TRANSIENT_SQLITE_CODES
    msg = str(exc).lower()
    return "database or disk is full" in msg or "database is locked" in msg or "database is busy" in msg


def _safe_rollback(conn: sqlite3.Connection) -> None:
    if conn.in_transaction:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass


def _sanitize_http_status(val: Any) -> int | None:
    if type(val) is int and 100 <= val <= 599:
        return val
    return None


def _sanitize_candidates(candidates: list[list[dict]]) -> list[list[dict]]:
    out_rows: list[list[dict]] = []
    for row in candidates[:12]:
        clean_row: list[dict] = []
        for cand in row[:5]:
            if not isinstance(cand, dict):
                continue
            hero = cand.get("champion_en")
            name = cand.get("champion_zh")
            score = cand.get("score")
            slots = cand.get("slots")
            if (
                isinstance(hero, str)
                and isinstance(name, str)
                and isinstance(score, (int, float))
                and not isinstance(score, bool)
                and math.isfinite(float(score))
                and isinstance(slots, list)
                and len(slots) == 4
                and all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
                    for v in slots
                )
            ):
                clean_row.append(
                    {
                        "champion_en": hero[:64],
                        "champion_zh": name[:64],
                        "score": round(float(score), 4),
                        "slots": [round(float(v), 4) for v in slots],
                    }
                )
        out_rows.append(clean_row)
    return out_rows


def _sanitize_decisions(decisions: dict[int, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for idx, code in decisions.items():
        if type(idx) is int and idx >= 0 and code in _ALLOWED_DECISIONS:
            out[str(idx)] = code
    return out


def _build_details(
    *,
    pk: str,
    material: Material,
    index_version: str,
    candidates: list[list[dict]],
    remaining: list[int],
    decisions: dict[int, str],
    final_status: str | None,
    final_reason: str | None,
    vlm_attempted: bool,
    vlm_outcome: VlmOutcome | None,
    model_name: str | None,
    prompt_version: str | None,
    requests_charged: int,
    match_ms: int,
    vlm_ms: int,
    total_ms: int,
) -> dict[str, Any]:
    effective_model = _sanitize_model_id(vlm_outcome.model if vlm_outcome and vlm_outcome.model else model_name)
    effective_prompt = _sanitize_code(
        vlm_outcome.prompt_version if vlm_outcome and vlm_outcome.prompt_version else prompt_version
    )
    resp_bytes: int | None = None
    resp_sha256: str | None = None
    if vlm_outcome is not None and isinstance(vlm_outcome.content, str):
        raw_content = vlm_outcome.content.encode("utf-8", errors="replace")
        resp_bytes = len(raw_content)
        resp_sha256 = hashlib.sha256(raw_content).hexdigest()

    pt, ct, tt, tokens_present = _sanitize_tokens(vlm_outcome)
    usage_known = vlm_attempted and tokens_present

    return {
        "part_key": pk,
        "extractor_version": _sanitize_code(material.extractor_version) or "",
        "resolver_version": RESOLVER_VERSION,
        "index_version": _sanitize_code(index_version) or "",
        "prompt_version": effective_prompt,
        "model": effective_model,
        "segments": [
            {
                "start_sec": float(item["start_sec"]),
                "end_sec": float(item["end_sec"]),
                "continues_from_prev_part": bool(item.get("continues_from_prev_part", False)),
                "continues_to_next_part": bool(item.get("continues_to_next_part", False)),
            }
            for item in material.timeline
        ],
        "hud_timeline_indices": [int(i) for i in material.indices],
        "candidates": _sanitize_candidates(candidates),
        "remaining": [int(i) for i in remaining],
        "vlm_decisions": _sanitize_decisions(decisions),
        "vlm_outcome": {
            "attempted": bool(vlm_attempted),
            "error": _sanitize_code(vlm_outcome.error) if vlm_outcome else None,
            "http_status": _sanitize_http_status(vlm_outcome.http_status) if vlm_outcome else None,
            "response_bytes": resp_bytes,
            "response_sha256": resp_sha256,
            "usage_known": bool(usage_known),
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": tt,
        },
        "final_status": final_status,
        "final_reason": _sanitize_code(final_reason),
        "timings_ms": {
            "match_ms": max(0, int(match_ms)),
            "vlm_ms": max(0, int(vlm_ms)),
            "total_ms": max(0, int(total_ms)),
        },
        "requests_charged": 1 if requests_charged else 0,
    }


def _failed_response(reason: str) -> dict[str, Any]:
    return {
        "version": VOD_CONTRACT_VERSION,
        "status": "failed",
        "reason": validate_vod_reason(reason),
        "timeline": [],
    }


def _recovered_response_from_timeline(timeline: list[dict[str, Any]], reason: str = "vlm_outcome_unknown") -> dict[str, Any]:
    checked = validate_vod_timeline(timeline)
    hits = sum(1 for item in checked if item.get("title") is not None)
    if hits > 0:
        return {
            "version": VOD_CONTRACT_VERSION,
            "status": "partial",
            "reason": validate_vod_reason(reason),
            "timeline": checked,
        }
    return _failed_response(reason)


class _InFlightWaiter:
    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.done = False


_SCHEMA_SQL = """
CREATE TABLE store_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE parts (
    part_key TEXT PRIMARY KEY,
    fingerprint TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('claimed', 'dispatch_reserved', 'final')),
    created_at REAL NOT NULL,
    finished_at REAL,
    expires_at REAL NOT NULL,
    quota_day TEXT,
    confirmed_timeline_json TEXT,
    remaining_json TEXT,
    final_json TEXT,
    details_json TEXT,
    hud_jpeg BLOB,
    stored_bytes INTEGER NOT NULL CHECK (stored_bytes >= 0)
);

CREATE INDEX idx_parts_expires ON parts (expires_at);
CREATE INDEX idx_parts_evict ON parts (state, created_at);

CREATE TABLE part_tombstones (
    part_key TEXT PRIMARY KEY,
    expired_at REAL NOT NULL
);

CREATE TABLE daily_usage (
    day TEXT PRIMARY KEY,
    requests INTEGER NOT NULL DEFAULT 0 CHECK (requests >= 0),
    prompt_tokens INTEGER NOT NULL DEFAULT 0 CHECK (prompt_tokens >= 0),
    completion_tokens INTEGER NOT NULL DEFAULT 0 CHECK (completion_tokens >= 0),
    total_tokens INTEGER NOT NULL DEFAULT 0 CHECK (total_tokens >= 0),
    usage_unknown_count INTEGER NOT NULL DEFAULT 0 CHECK (usage_unknown_count >= 0)
);
"""


class CenterStore:
    """Exclusive single-instance persistent SQLite store for VodMark v2 Center."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        daily_quota: int = DEFAULT_DAILY_QUOTA,
        tz: str | tzinfo = DEFAULT_TIMEZONE,
        retention_sec: int = DEFAULT_RETENTION_SEC,
        max_storage_bytes: int = DEFAULT_MAX_STORAGE_BYTES,
        idle_cleanup_interval_sec: float | None = 300.0,
        wall_clock: Callable[[], float] | None = None,
        mono_clock: Callable[[], float] | None = None,
    ) -> None:
        if type(daily_quota) is not int or daily_quota < 0:
            raise ValueError("daily_quota must be a non-negative int")
        if type(retention_sec) is not int or retention_sec <= 0:
            raise ValueError("retention_sec must be a positive int")
        if type(max_storage_bytes) is not int or max_storage_bytes <= 0:
            raise ValueError("max_storage_bytes must be a positive int")
        if idle_cleanup_interval_sec is not None and (
            not isinstance(idle_cleanup_interval_sec, (int, float))
            or isinstance(idle_cleanup_interval_sec, bool)
            or not math.isfinite(idle_cleanup_interval_sec)
            or idle_cleanup_interval_sec <= 0
        ):
            raise ValueError("idle_cleanup_interval_sec must be positive or None")

        self.data_dir = Path(data_dir)
        self.daily_quota = daily_quota
        self.tz = parse_timezone(tz)
        self.retention_sec = retention_sec
        self.max_storage_bytes = max_storage_bytes
        self._wall = wall_clock or time.time
        self._mono = mono_clock or time.monotonic

        self._db_lock = threading.Lock()
        self._waiters_lock = threading.Lock()
        self._waiters: dict[str, _InFlightWaiter] = {}
        self._closed = False
        self._healthy = True
        self._lock_fd: int | None = None
        self._resolved_dir: Path | None = None
        self._conn: sqlite3.Connection | None = None
        self._stop_event = threading.Event()
        self._idle_thread: threading.Thread | None = None

        self._open_and_initialize()

        if idle_cleanup_interval_sec is not None:
            self._idle_thread = threading.Thread(
                target=self._idle_cleanup_loop,
                args=(float(idle_cleanup_interval_sec),),
                name="vodmark-store-cleanup",
                daemon=True,
            )
            self._idle_thread.start()

    def __enter__(self) -> CenterStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _open_and_initialize(self) -> None:
        # 1. Validate / create private directory (0o700).
        if self.data_dir.is_symlink():
            raise StoreStateError("data_dir must not be a symlink")
        if self.data_dir.exists():
            if not self.data_dir.is_dir():
                raise StoreStateError("data_dir exists and is not a directory")
            try:
                os.chmod(self.data_dir, 0o700)
            except OSError as exc:
                raise StoreStateError("failed to enforce private directory permissions") from exc
        else:
            try:
                self.data_dir.mkdir(parents=True, mode=0o700)
                os.chmod(self.data_dir, 0o700)
            except OSError as exc:
                raise StoreStateError("failed to create private data directory") from exc

        resolved = self.data_dir.resolve()
        with _ACTIVE_DIRS_LOCK:
            if resolved in _ACTIVE_DIRS:
                raise StoreLockError("data_dir is already open in this process")
            _ACTIVE_DIRS.add(resolved)
        self._resolved_dir = resolved

        try:
            self._acquire_file_lock()
            self._open_sqlite_checked()
            self._recover_on_startup()
            self.cleanup()
        except Exception:
            self._release_resources()
            raise

    def _acquire_file_lock(self) -> None:
        lock_path = self.data_dir / "center.lock"
        if lock_path.is_symlink():
            raise StoreStateError("center.lock must not be a symlink")
        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(str(lock_path), flags, 0o600)
        except OSError as exc:
            raise StoreStateError("failed to open center.lock") from exc
        try:
            os.chmod(lock_path, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            raise StoreLockError("center data directory is locked by another instance") from exc
        except OSError as exc:
            os.close(fd)
            raise StoreLockError("failed to acquire exclusive directory lock") from exc
        self._lock_fd = fd

    def _open_sqlite_checked(self) -> None:
        db_path = self.data_dir / "center.db"
        sentinel_path = self.data_dir / ".store_initialized"
        sidecars = [
            self.data_dir / "center.db-wal",
            self.data_dir / "center.db-shm",
            self.data_dir / "center.db-journal",
        ]
        for p in (db_path, sentinel_path, *sidecars):
            if p.is_symlink():
                raise StoreStateError(f"refusing symlink in state directory: {p.name}")

        db_exists = db_path.exists()
        if not db_exists:
            if sentinel_path.exists() or any(p.exists() for p in sidecars):
                raise StoreStateError("established center database is missing; refusing silent reinitialization")
            self._initialize_fresh_db(db_path, sentinel_path)
            return

        # Existing DB: fail closed on empty/corrupt/invalid schema.
        try:
            if db_path.stat().st_size == 0:
                raise StoreStateError("center database is empty/corrupt")
        except OSError as exc:
            raise StoreStateError("cannot stat center database") from exc

        try:
            conn = sqlite3.connect(str(db_path), isolation_level=None, check_same_thread=False)
            self._conn = conn
            self._apply_runtime_pragmas(conn)
            check = conn.execute("PRAGMA quick_check").fetchall()
            if check != [("ok",)]:
                raise StoreStateError("center database failed integrity check")
            tables = {
                row[0]
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
            }
            if not _REQUIRED_TABLES.issubset(tables):
                raise StoreStateError("center database schema is incomplete")
            meta = dict(conn.execute("SELECT key, value FROM store_meta").fetchall())
            if meta.get("schema_version") != _SCHEMA_VERSION or meta.get("initialized") != "1":
                raise StoreStateError("center database schema version or initialization marker invalid")
            self._tighten_db_permissions(db_path)
            if not sentinel_path.exists():
                self._write_sentinel(sentinel_path)
        except StoreStateError:
            raise
        except (sqlite3.Error, OSError) as exc:
            raise StoreStateError("center database is corrupt or unreadable") from exc

    def _initialize_fresh_db(self, db_path: Path, sentinel_path: Path) -> None:
        try:
            conn = sqlite3.connect(str(db_path), isolation_level=None, check_same_thread=False)
            self._conn = conn
            os.chmod(db_path, 0o600)
            # auto_vacuum=INCREMENTAL must be set before any tables are created.
            conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
            conn.execute("PRAGMA journal_mode = WAL")
            self._apply_runtime_pragmas(conn)
            conn.execute("BEGIN IMMEDIATE")
            try:
                for stmt in _SCHEMA_SQL.strip().split(";"):
                    s = stmt.strip()
                    if s:
                        conn.execute(s)
                conn.execute("INSERT INTO store_meta (key, value) VALUES ('schema_version', ?)", (_SCHEMA_VERSION,))
                conn.execute("INSERT INTO store_meta (key, value) VALUES ('initialized', '1')")
                conn.execute("COMMIT")
            except Exception:
                _safe_rollback(conn)
                raise
            self._tighten_db_permissions(db_path)
            self._write_sentinel(sentinel_path)
        except (sqlite3.Error, OSError) as exc:
            raise StoreStateError("failed to initialize fresh center database") from exc

    def _apply_runtime_pragmas(self, conn: sqlite3.Connection) -> None:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA secure_delete = ON")
        conn.execute("PRAGMA synchronous = FULL")
        conn.execute(f"PRAGMA journal_size_limit = {DEFAULT_JOURNAL_SIZE_LIMIT}")
        conn.execute("PRAGMA wal_autocheckpoint = 1000")

    def _tighten_db_permissions(self, db_path: Path) -> None:
        for suffix in ("", "-wal", "-shm"):
            p = Path(f"{db_path}{suffix}")
            if p.exists() and not p.is_symlink():
                os.chmod(p, 0o600)

    def _write_sentinel(self, sentinel_path: Path) -> None:
        flags = os.O_CREAT | os.O_WRONLY | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(str(sentinel_path), flags, 0o600)
        try:
            os.write(fd, b"vodmark-center-v1\n")
            os.fsync(fd)
        finally:
            os.close(fd)
        os.chmod(sentinel_path, 0o600)

    def _recover_on_startup(self) -> None:
        with self._db_lock:
            conn = self._require_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                now = self._wall()
                self._expire_due_locked(conn, now)
                # Unreserved work ('claimed') was never charged or dispatched: delete to allow clean re-run.
                conn.execute("DELETE FROM parts WHERE state = 'claimed'")

                # Reserved work without final commit becomes vlm_outcome_unknown preserving confirmed titles.
                rows = conn.execute(
                    """
                    SELECT part_key, quota_day, confirmed_timeline_json, details_json, hud_jpeg
                    FROM parts
                    WHERE state = 'dispatch_reserved'
                    """
                ).fetchall()
                for pk, quota_day, confirmed_raw, details_raw, hud_jpeg in rows:
                    self._finalize_reserved_row_locked(
                        conn,
                        pk=pk,
                        quota_day=quota_day,
                        confirmed_raw=confirmed_raw,
                        details_raw=details_raw,
                        hud_jpeg=hud_jpeg,
                        now=now,
                    )
                conn.execute("COMMIT")
            except Exception:
                _safe_rollback(conn)
                raise

    def _require_conn(self) -> sqlite3.Connection:
        if self._closed or self._conn is None:
            raise StoreError("CenterStore is closed")
        return self._conn

    def _day_key(self, ts: float) -> str:
        return datetime.fromtimestamp(ts, tz=self.tz).strftime("%Y-%m-%d")

    def _expire_due_locked(self, conn: sqlite3.Connection, now: float) -> int:
        rows = conn.execute(
            "SELECT part_key, state, quota_day FROM parts WHERE expires_at <= ?",
            (now,),
        ).fetchall()
        if not rows:
            return 0
        for pk, state, day in rows:
            # An abandoned reservation already cost one request. Purge the
            # checkpoint without replaying it or charging the current day.
            if state == "dispatch_reserved":
                conn.execute(
                    "UPDATE daily_usage SET usage_unknown_count = usage_unknown_count + 1 WHERE day = ?",
                    (day,),
                )
            conn.execute(
                "INSERT OR IGNORE INTO part_tombstones (part_key, expired_at) VALUES (?, ?)",
                (pk, now),
            )
            conn.execute("DELETE FROM parts WHERE part_key = ?", (pk,))
        return len(rows)

    def _total_stored_bytes_locked(self, conn: sqlite3.Connection) -> int:
        row = conn.execute("SELECT COALESCE(SUM(stored_bytes), 0) FROM parts").fetchone()
        return int(row[0]) if row else 0

    def _evict_for_space_locked(
        self,
        conn: sqlite3.Connection,
        delta_bytes: int,
        exclude_key: str | None,
        now: float,
    ) -> tuple[bool, int]:
        total = self._total_stored_bytes_locked(conn)
        if total + delta_bytes <= self.max_storage_bytes:
            return True, 0

        if exclude_key is not None:
            evictable_row = conn.execute(
                "SELECT COALESCE(SUM(stored_bytes), 0) FROM parts WHERE state = 'final' AND part_key != ?",
                (exclude_key,),
            ).fetchone()
        else:
            evictable_row = conn.execute(
                "SELECT COALESCE(SUM(stored_bytes), 0) FROM parts WHERE state = 'final'"
            ).fetchone()
        evictable = int(evictable_row[0]) if evictable_row else 0
        if (total - evictable) + delta_bytes > self.max_storage_bytes:
            # Impossible to fit even after evicting all unrelated finals; never discard them.
            return False, 0

        evicted = 0
        while total + delta_bytes > self.max_storage_bytes:
            if exclude_key is not None:
                row = conn.execute(
                    """
                    SELECT part_key, stored_bytes FROM parts
                    WHERE state = 'final' AND part_key != ?
                    ORDER BY created_at ASC, rowid ASC
                    LIMIT 1
                    """,
                    (exclude_key,),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT part_key, stored_bytes FROM parts
                    WHERE state = 'final'
                    ORDER BY created_at ASC, rowid ASC
                    LIMIT 1
                    """
                ).fetchone()
            if row is None:
                return False, evicted
            victim_key, victim_bytes = row[0], int(row[1])
            conn.execute(
                "INSERT OR IGNORE INTO part_tombstones (part_key, expired_at) VALUES (?, ?)",
                (victim_key, now),
            )
            conn.execute("DELETE FROM parts WHERE part_key = ?", (victim_key,))
            total -= victim_bytes
            evicted += 1
        return True, evicted

    def _fit_and_store_final_locked(
        self,
        conn: sqlite3.Connection,
        *,
        pk: str,
        now: float,
        final_json: str,
        details_json: str | None,
        hud_blob: bytes | None,
    ) -> bool:
        """Persist final record within max_storage_bytes, shedding optional data or tombstoning."""
        row = conn.execute("SELECT stored_bytes FROM parts WHERE part_key = ?", (pk,)).fetchone()
        old_bytes = int(row[0]) if row else 0

        candidates: list[tuple[str | None, bytes | None]] = [(details_json, hud_blob)]
        if hud_blob is not None:
            candidates.append((details_json, None))
        if details_json is not None:
            candidates.append((None, None))

        for cand_details, cand_hud in candidates:
            new_bytes = _utf8_len(final_json) + _utf8_len(cand_details) + (len(cand_hud) if cand_hud else 0)
            delta = new_bytes - old_bytes
            fits, _ = self._evict_for_space_locked(conn, delta, pk, now)
            if fits:
                conn.execute(
                    """
                    UPDATE parts
                    SET state = 'final',
                        finished_at = ?,
                        confirmed_timeline_json = NULL,
                        remaining_json = NULL,
                        final_json = ?,
                        details_json = ?,
                        hud_jpeg = ?,
                        stored_bytes = ?
                    WHERE part_key = ?
                    """,
                    (now, final_json, cand_details, cand_hud, new_bytes, pk),
                )
                return True

        # Even terminal response alone cannot fit: atomically tombstone & delete without evicting unrelated finals.
        conn.execute(
            "INSERT OR IGNORE INTO part_tombstones (part_key, expired_at) VALUES (?, ?)",
            (pk, now),
        )
        conn.execute("DELETE FROM parts WHERE part_key = ?", (pk,))
        return False

    def _finalize_reserved_row_locked(
        self,
        conn: sqlite3.Connection,
        *,
        pk: str,
        quota_day: str | None,
        confirmed_raw: str | None,
        details_raw: str | None,
        hud_jpeg: bytes | None,
        now: float,
    ) -> dict[str, Any]:
        timeline = json.loads(confirmed_raw) if confirmed_raw else []
        final_resp = _recovered_response_from_timeline(timeline, "vlm_outcome_unknown")
        final_json = _encode_json(final_resp)

        details = json.loads(details_raw) if details_raw else {"part_key": pk}
        details["final_status"] = final_resp["status"]
        details["final_reason"] = final_resp.get("reason")
        vlm_out = details.get("vlm_outcome")
        if not isinstance(vlm_out, dict):
            vlm_out = {}
        vlm_out.update(
            {
                "attempted": True,
                "error": "vlm_outcome_unknown",
                "usage_known": False,
            }
        )
        details["vlm_outcome"] = vlm_out
        details_json = _encode_json(details)

        self._fit_and_store_final_locked(
            conn,
            pk=pk,
            now=now,
            final_json=final_json,
            details_json=details_json,
            hud_blob=hud_jpeg,
        )
        if quota_day:
            conn.execute(
                """
                INSERT INTO daily_usage (day, requests, usage_unknown_count)
                VALUES (?, 0, 1)
                ON CONFLICT(day) DO UPDATE SET
                    usage_unknown_count = usage_unknown_count + 1
                """,
                (quota_day,),
            )
        return final_resp

    def _reclaim_pages_locked(self, conn: sqlite3.Connection) -> None:
        freelist = conn.execute("PRAGMA freelist_count").fetchone()[0]
        if freelist > 0:
            conn.execute("PRAGMA incremental_vacuum(0)").fetchall()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()

    def cleanup(self) -> dict[str, int]:
        """Run expiry, capacity eviction, incremental vacuum, and bounded WAL checkpoint."""
        with self._db_lock:
            if self._closed or self._conn is None:
                return {"expired": 0, "evicted": 0}
            conn = self._conn
            conn.execute("BEGIN IMMEDIATE")
            try:
                now = self._wall()
                expired = self._expire_due_locked(conn, now)
                _, evicted = self._evict_for_space_locked(conn, 0, None, now)
                conn.execute("COMMIT")
            except Exception:
                _safe_rollback(conn)
                raise
            if expired > 0 or evicted > 0:
                self._reclaim_pages_locked(conn)
            else:
                # Reclaim any lingering freelist pages during idle/startup cleanup.
                freelist = conn.execute("PRAGMA freelist_count").fetchone()[0]
                if freelist > 0:
                    conn.execute("PRAGMA incremental_vacuum(0)").fetchall()
            return {"expired": expired, "evicted": evicted}

    def _idle_cleanup_loop(self, interval_sec: float) -> None:
        while not self._stop_event.wait(timeout=interval_sec):
            try:
                self.cleanup()
            except Exception:
                # Never crash background cleanup thread; health is checked on foreground ops.
                pass

    def daily_usage(self, day: str | None = None) -> dict[str, Any]:
        """Return aggregated quota/token counters for a trusted-timezone calendar day."""
        target_day = day if day is not None else self._day_key(self._wall())
        with self._db_lock:
            conn = self._require_conn()
            row = conn.execute(
                """
                SELECT requests, prompt_tokens, completion_tokens, total_tokens, usage_unknown_count
                FROM daily_usage
                WHERE day = ?
                """,
                (target_day,),
            ).fetchone()
        if row is None:
            return {
                "day": target_day,
                "requests": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "usage_unknown_count": 0,
            }
        return {
            "day": target_day,
            "requests": int(row[0]),
            "prompt_tokens": int(row[1]),
            "completion_tokens": int(row[2]),
            "total_tokens": int(row[3]),
            "usage_unknown_count": int(row[4]),
        }

    def stats(self) -> dict[str, Any]:
        """Return read-only store statistics."""
        with self._db_lock:
            conn = self._require_conn()
            parts_count = int(conn.execute("SELECT COUNT(*) FROM parts").fetchone()[0])
            in_flight = int(
                conn.execute("SELECT COUNT(*) FROM parts WHERE state != 'final'").fetchone()[0]
            )
            tombstones = int(conn.execute("SELECT COUNT(*) FROM part_tombstones").fetchone()[0])
            stored_bytes = self._total_stored_bytes_locked(conn)
            freelist = int(conn.execute("PRAGMA freelist_count").fetchone()[0])
        return {
            "parts": parts_count,
            "in_flight": in_flight,
            "tombstones": tombstones,
            "stored_bytes": stored_bytes,
            "max_storage_bytes": self.max_storage_bytes,
            "freelist_count": freelist,
            "healthy": self._healthy,
        }

    def _create_owner_waiter(self, pk: str) -> _InFlightWaiter:
        with self._waiters_lock:
            waiter = _InFlightWaiter()
            self._waiters[pk] = waiter
            return waiter

    def _get_live_waiter(self, pk: str) -> _InFlightWaiter | None:
        with self._waiters_lock:
            waiter = self._waiters.get(pk)
            if waiter is not None and not waiter.done:
                return waiter
            return None

    def _release_waiter(self, pk: str, waiter: _InFlightWaiter) -> None:
        with self._waiters_lock:
            if self._waiters.get(pk) is waiter:
                del self._waiters[pk]
        with waiter.cond:
            waiter.done = True
            waiter.cond.notify_all()

    def _claim_or_lookup(
        self,
        pk: str,
        fp: str,
        clean_hud: bytes | None,
    ) -> tuple[str, dict[str, Any] | None, _InFlightWaiter | None]:
        """Atomically inspect or claim part_key.

        Returns (action, response, waiter) where action is one of:
        - 'replay': return response immediately
        - 'wait': wait on waiter for in-flight owner
        - 'owner': caller owns the part_key and must release waiter on exit
        """
        initial_bytes = len(clean_hud) if clean_hud is not None else 0

        with self._db_lock:
            conn = self._require_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                now = self._wall()
                self._expire_due_locked(conn, now)

                row = conn.execute(
                    """
                    SELECT fingerprint, state, final_json, quota_day,
                           confirmed_timeline_json, details_json, hud_jpeg
                    FROM parts WHERE part_key = ?
                    """,
                    (pk,),
                ).fetchone()
                if row is not None:
                    existing_fp, state, final_raw, quota_day, confirmed_raw, details_raw, hud_jpeg = row
                    if existing_fp != fp:
                        conn.execute("COMMIT")
                        return "replay", _failed_response("part_conflict"), None
                    if state == "final" and final_raw is not None:
                        conn.execute("COMMIT")
                        return "replay", json.loads(final_raw), None
                    # Only attach to an active live owner; never create an orphan waiter.
                    waiter = self._get_live_waiter(pk)
                    if waiter is not None:
                        conn.execute("COMMIT")
                        return "wait", None, waiter
                    if state == "dispatch_reserved":
                        # Post-send commit failed and owner exited: recover confirmed checkpoint, never re-send.
                        final_resp = self._finalize_reserved_row_locked(
                            conn,
                            pk=pk,
                            quota_day=quota_day,
                            confirmed_raw=confirmed_raw,
                            details_raw=details_raw,
                            hud_jpeg=hud_jpeg,
                            now=now,
                        )
                        conn.execute("COMMIT")
                        return "replay", final_resp, None
                    # Orphaned unreserved 'claimed' row with no live owner: remove and reclaim cleanly.
                    conn.execute("DELETE FROM parts WHERE part_key = ? AND state = 'claimed'", (pk,))

                tomb = conn.execute(
                    "SELECT 1 FROM part_tombstones WHERE part_key = ?",
                    (pk,),
                ).fetchone()
                if tomb is not None:
                    conn.execute("COMMIT")
                    return "replay", _failed_response("result_expired"), None

                # New part: check capacity (accounting for in-flight bytes).
                fits, _ = self._evict_for_space_locked(conn, initial_bytes, None, now)
                if not fits:
                    conn.execute("COMMIT")
                    return "replay", _failed_response("internal_error"), None

                conn.execute(
                    """
                    INSERT INTO parts (
                        part_key, fingerprint, state, created_at, expires_at, hud_jpeg, stored_bytes
                    ) VALUES (?, ?, 'claimed', ?, ?, ?, ?)
                    """,
                    (pk, fp, now, now + self.retention_sec, clean_hud, initial_bytes),
                )
                conn.execute("COMMIT")
                # Register fresh owner waiter only after durable INSERT+COMMIT succeeds, still under _db_lock.
                waiter = self._create_owner_waiter(pk)
                return "owner", None, waiter
            except Exception:
                _safe_rollback(conn)
                raise

    def _wait_for_owner(
        self,
        pk: str,
        fp: str,
        waiter: _InFlightWaiter,
        deadline: float,
    ) -> dict[str, Any] | None:
        current_waiter = waiter
        while True:
            while True:
                remaining = deadline - self._mono()
                with current_waiter.cond:
                    if current_waiter.done:
                        break
                    if remaining <= 0:
                        break
                    current_waiter.cond.wait(timeout=min(remaining, 0.05))

            # Re-read durable state after wakeup or deadline.
            next_waiter: _InFlightWaiter | None = None
            try:
                with self._db_lock:
                    conn = self._require_conn()
                    conn.execute("BEGIN IMMEDIATE")
                    try:
                        now = self._wall()
                        self._expire_due_locked(conn, now)
                        row = conn.execute(
                            """
                            SELECT fingerprint, state, final_json, quota_day,
                                   confirmed_timeline_json, details_json, hud_jpeg
                            FROM parts WHERE part_key = ?
                            """,
                            (pk,),
                        ).fetchone()
                        tomb = None
                        recovered_resp: dict[str, Any] | None = None
                        if row is not None:
                            existing_fp, state, final_raw, quota_day, confirmed_raw, details_raw, hud_jpeg = row
                            if existing_fp == fp and state != "final":
                                next_waiter = self._get_live_waiter(pk)
                                if next_waiter is None and state == "dispatch_reserved":
                                    recovered_resp = self._finalize_reserved_row_locked(
                                        conn,
                                        pk=pk,
                                        quota_day=quota_day,
                                        confirmed_raw=confirmed_raw,
                                        details_raw=details_raw,
                                        hud_jpeg=hud_jpeg,
                                        now=now,
                                    )
                        else:
                            tomb = conn.execute(
                                "SELECT 1 FROM part_tombstones WHERE part_key = ?",
                                (pk,),
                            ).fetchone()
                        conn.execute("COMMIT")
                    except Exception:
                        _safe_rollback(conn)
                        raise
            except sqlite3.Error:
                return _failed_response("internal_error")

            if row is not None:
                existing_fp, state, final_raw = row[0], row[1], row[2]
                if existing_fp != fp:
                    return _failed_response("part_conflict")
                if state == "final" and final_raw is not None:
                    return json.loads(final_raw)
                if recovered_resp is not None:
                    return recovered_resp
                if state == "claimed" and next_waiter is None and self._mono() < deadline:
                    return None  # Re-enter atomic claim with the original request deadline.
                if next_waiter is not None and self._mono() < deadline:
                    current_waiter = next_waiter
                    continue
                return _failed_response("resolve_in_progress")
            if tomb is not None:
                return _failed_response("result_expired")
            return _failed_response("internal_error")

    def _delete_unreserved_claim(self, pk: str) -> None:
        try:
            with self._db_lock:
                if self._closed or self._conn is None:
                    return
                conn = self._conn
                conn.execute("BEGIN IMMEDIATE")
                try:
                    conn.execute("DELETE FROM parts WHERE part_key = ? AND state = 'claimed'", (pk,))
                    conn.execute("COMMIT")
                except Exception:
                    _safe_rollback(conn)
        except Exception:
            pass

    def _commit_final(
        self,
        *,
        pk: str,
        final_resp: dict[str, Any],
        details: dict[str, Any],
        clean_hud: bytes | None,
        quota_day: str | None,
        vlm_outcome: VlmOutcome | None,
        vlm_attempted: bool,
    ) -> None:
        final_json = _encode_json(final_resp)
        details_json = _encode_json(details)
        pt, ct, tt, usage_known = _sanitize_tokens(vlm_outcome)

        with self._db_lock:
            conn = self._require_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                now = self._wall()
                self._expire_due_locked(conn, now)
                if not conn.execute("SELECT 1 FROM parts WHERE part_key = ?", (pk,)).fetchone():
                    # Expiry already closed and accounted for this reservation.
                    conn.execute("COMMIT")
                    return
                self._fit_and_store_final_locked(
                    conn,
                    pk=pk,
                    now=now,
                    final_json=final_json,
                    details_json=details_json,
                    hud_blob=clean_hud,
                )

                if vlm_attempted and quota_day is not None:
                    conn.execute(
                        """
                        INSERT INTO daily_usage (
                            day, requests, prompt_tokens, completion_tokens, total_tokens, usage_unknown_count
                        ) VALUES (?, 0, ?, ?, ?, ?)
                        ON CONFLICT(day) DO UPDATE SET
                            prompt_tokens = prompt_tokens + excluded.prompt_tokens,
                            completion_tokens = completion_tokens + excluded.completion_tokens,
                            total_tokens = total_tokens + excluded.total_tokens,
                            usage_unknown_count = usage_unknown_count + excluded.usage_unknown_count
                        """,
                        (
                            quota_day,
                            pt or 0,
                            ct or 0,
                            tt or 0,
                            0 if usage_known else 1,
                        ),
                    )
                conn.execute("COMMIT")
            except Exception:
                _safe_rollback(conn)
                raise

    def _try_reserve_dispatch(
        self,
        *,
        pk: str,
        plan: Resolution,
        clean_hud: bytes | None,
        details: dict[str, Any],
        vlm_deadline: float,
    ) -> tuple[str, str | None]:
        """Atomically verify deadline, quota, space, increment counter, and persist dispatch_reserved.

        Returns (status, quota_day) where status is one of:
        - 'reserved': committed; caller is authorized for a single VLM dispatch
        - 'timeout': vlm_deadline already expired after acquiring DB lock; counter not incremented
        - 'quota_exceeded': quota exhausted; counter not incremented
        - 'no_space': insufficient retention space; counter not incremented
        """
        confirmed_json = _encode_json(plan.timeline)
        remaining_json = _encode_json(plan.remaining)
        details_json = _encode_json(details)
        new_bytes = (
            _utf8_len(confirmed_json)
            + _utf8_len(remaining_json)
            + _utf8_len(details_json)
            + (len(clean_hud) if clean_hud else 0)
        )

        with self._db_lock:
            conn = self._require_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                if self._mono() >= vlm_deadline:
                    conn.execute("COMMIT")
                    return "timeout", None

                now = self._wall()
                self._expire_due_locked(conn, now)

                # Check daily quota before space/reservation.
                if self.daily_quota <= 0:
                    conn.execute("COMMIT")
                    return "quota_exceeded", None
                day_key = self._day_key(self._wall())
                row_q = conn.execute(
                    "SELECT requests FROM daily_usage WHERE day = ?",
                    (day_key,),
                ).fetchone()
                used = int(row_q[0]) if row_q else 0
                if used >= self.daily_quota:
                    conn.execute("COMMIT")
                    return "quota_exceeded", None

                row_p = conn.execute(
                    "SELECT stored_bytes FROM parts WHERE part_key = ? AND state = 'claimed'",
                    (pk,),
                ).fetchone()
                if row_p is None:
                    conn.execute("COMMIT")
                    return "expired", None
                old_bytes = int(row_p[0])
                delta = new_bytes - old_bytes

                fits, _ = self._evict_for_space_locked(conn, delta, pk, now)
                if not fits:
                    conn.execute("COMMIT")
                    return "no_space", None

                # Atomically increment counter + persist confirmed checkpoint + dispatch_reserved.
                conn.execute(
                    """
                    INSERT INTO daily_usage (day, requests)
                    VALUES (?, 1)
                    ON CONFLICT(day) DO UPDATE SET requests = requests + 1
                    """,
                    (day_key,),
                )
                conn.execute(
                    """
                    UPDATE parts
                    SET state = 'dispatch_reserved',
                        quota_day = ?,
                        confirmed_timeline_json = ?,
                        remaining_json = ?,
                        details_json = ?,
                        hud_jpeg = ?,
                        stored_bytes = ?
                    WHERE part_key = ? AND state = 'claimed'
                    """,
                    (day_key, confirmed_json, remaining_json, details_json, clean_hud, new_bytes, pk),
                )
                conn.execute("COMMIT")
                return "reserved", day_key
            except Exception:
                _safe_rollback(conn)
                raise

    def _commit_unreserved_terminal(
        self,
        *,
        pk: str,
        material: Material,
        resolver: Resolver,
        plan: Resolution,
        clean_hud: bytes | None,
        error: str | None,
        model_name: str | None,
        prompt_version: str | None,
        match_ms: int,
        start_mono: float,
    ) -> dict[str, Any]:
        final_resp = plan.finish(error=error) if error is not None else plan.finish()
        total_ms = int(round((self._mono() - start_mono) * 1000))
        details = _build_details(
            pk=pk,
            material=material,
            index_version=resolver.index.version,
            candidates=plan.candidates,
            remaining=plan.remaining,
            decisions=plan.decisions,
            final_status=final_resp["status"],
            final_reason=final_resp.get("reason"),
            vlm_attempted=False,
            vlm_outcome=None,
            model_name=model_name,
            prompt_version=prompt_version,
            requests_charged=0,
            match_ms=match_ms,
            vlm_ms=0,
            total_ms=total_ms,
        )
        try:
            self._commit_final(
                pk=pk,
                final_resp=final_resp,
                details=details,
                clean_hud=clean_hud,
                quota_day=None,
                vlm_outcome=None,
                vlm_attempted=False,
            )
        except sqlite3.Error:
            self._delete_unreserved_claim(pk)
            return plan.finish(error="internal_error")
        return final_resp

    def resolve(
        self,
        material: Material,
        resolver: Resolver,
        *,
        vlm: VlmCallback | None = None,
        timeout_sec: float = 50.0,
        persist_margin_sec: float = 2.0,
        model_name: str | None = None,
        prompt_version: str | None = None,
    ) -> dict[str, Any]:
        """Run full §9.3/§9.4 deduplicated resolution with durable replay and quota reservation."""
        start_mono = self._mono()
        deadline = start_mono + max(0.0, float(timeout_sec))

        if self._closed or not self._healthy:
            return _failed_response("internal_error")

        pk = part_key(material.part_id)
        fp = material_fingerprint(material)
        clean_hud = _encode_clean_hud(material.hud)

        while True:
            try:
                action, replay_resp, waiter = self._claim_or_lookup(pk, fp, clean_hud)
            except sqlite3.DatabaseError as exc:
                if not _is_transient_sqlite_error(exc):
                    self._healthy = False
                return _failed_response("internal_error")
            except sqlite3.Error:
                return _failed_response("internal_error")

            if action == "owner":
                break
            if action == "wait":
                assert waiter is not None
                replay_resp = self._wait_for_owner(pk, fp, waiter, deadline)
            if replay_resp is not None:
                return replay_resp

        assert waiter is not None
        reserved = False
        try:
            # Local icon matching strictly outside any DB lock.
            match_start = self._mono()
            plan = resolver.prepare(material)
            match_ms = int(round((self._mono() - match_start) * 1000))

            # No VLM needed: terminal input, no HUD, or full icon hits.
            if material.status != "ready" or material.hud is None or not plan.remaining:
                return self._commit_unreserved_terminal(
                    pk=pk,
                    material=material,
                    resolver=resolver,
                    plan=plan,
                    clean_hud=clean_hud,
                    error=None,
                    model_name=model_name,
                    prompt_version=prompt_version,
                    match_ms=match_ms,
                    start_mono=start_mono,
                )

            # Missed rows exist: check if VLM is disabled/unconfigured.
            if vlm is None:
                return self._commit_unreserved_terminal(
                    pk=pk,
                    material=material,
                    resolver=resolver,
                    plan=plan,
                    clean_hud=clean_hud,
                    error="vlm_not_configured",
                    model_name=model_name,
                    prompt_version=prompt_version,
                    match_ms=match_ms,
                    start_mono=start_mono,
                )

            # Check actual vlm_deadline before reserving quota.
            vlm_deadline = deadline - max(0.0, float(persist_margin_sec))
            if self._mono() >= vlm_deadline:
                return self._commit_unreserved_terminal(
                    pk=pk,
                    material=material,
                    resolver=resolver,
                    plan=plan,
                    clean_hud=clean_hud,
                    error="vlm_timeout",
                    model_name=model_name,
                    prompt_version=prompt_version,
                    match_ms=match_ms,
                    start_mono=start_mono,
                )

            # Prepare checkpoint details and atomically reserve quota + confirmed titles BEFORE dispatch.
            checkpoint_details = _build_details(
                pk=pk,
                material=material,
                index_version=resolver.index.version,
                candidates=plan.candidates,
                remaining=plan.remaining,
                decisions={},
                final_status=None,
                final_reason=None,
                vlm_attempted=True,
                vlm_outcome=None,
                model_name=model_name,
                prompt_version=prompt_version,
                requests_charged=1,
                match_ms=match_ms,
                vlm_ms=0,
                total_ms=int(round((self._mono() - start_mono) * 1000)),
            )

            try:
                res_status, quota_day = self._try_reserve_dispatch(
                    pk=pk,
                    plan=plan,
                    clean_hud=clean_hud,
                    details=checkpoint_details,
                    vlm_deadline=vlm_deadline,
                )
            except sqlite3.Error:
                # Never send VLM on storage failure; preserve confirmed icon hits.
                self._delete_unreserved_claim(pk)
                return plan.finish(error="internal_error")

            if res_status == "expired":
                return _failed_response("result_expired")
            if res_status == "timeout":
                return self._commit_unreserved_terminal(
                    pk=pk,
                    material=material,
                    resolver=resolver,
                    plan=plan,
                    clean_hud=clean_hud,
                    error="vlm_timeout",
                    model_name=model_name,
                    prompt_version=prompt_version,
                    match_ms=match_ms,
                    start_mono=start_mono,
                )

            if res_status == "quota_exceeded":
                return self._commit_unreserved_terminal(
                    pk=pk,
                    material=material,
                    resolver=resolver,
                    plan=plan,
                    clean_hud=clean_hud,
                    error="vlm_quota_exceeded",
                    model_name=model_name,
                    prompt_version=prompt_version,
                    match_ms=match_ms,
                    start_mono=start_mono,
                )

            if res_status == "no_space":
                # Insufficient retention space: refuse reservation, never send VLM.
                self._delete_unreserved_claim(pk)
                return plan.finish(error="internal_error")

            # Reservation committed durably! Re-check deadline before invoking callback.
            reserved = True
            assert plan.jpeg is not None
            vlm_start = self._mono()
            if vlm_start >= vlm_deadline:
                # Already durably charged: never refund or send past deadline; settle unknown with hits.
                outcome = VlmOutcome(error="vlm_outcome_unknown")
                vlm_ms = 0
            else:
                try:
                    outcome = vlm(
                        VlmRequest(
                            jpeg=plan.jpeg,
                            rows=len(plan.remaining),
                            deadline_monotonic=vlm_deadline,
                        )
                    )
                    if not isinstance(outcome, VlmOutcome):
                        outcome = VlmOutcome(error="vlm_invalid_response")
                except TimeoutError:
                    outcome = VlmOutcome(error="vlm_timeout")
                except Exception:
                    outcome = VlmOutcome(error="vlm_outcome_unknown")
                vlm_ms = int(round((self._mono() - vlm_start) * 1000))

            safe_error = _sanitize_code(outcome.error) if outcome.error is not None else None
            if outcome.error is not None and safe_error is None:
                safe_error = "vlm_upstream_error"
            final_resp = plan.finish(outcome.content, error=safe_error)
            total_ms = int(round((self._mono() - start_mono) * 1000))

            details = _build_details(
                pk=pk,
                material=material,
                index_version=resolver.index.version,
                candidates=plan.candidates,
                remaining=plan.remaining,
                decisions=plan.decisions,
                final_status=final_resp["status"],
                final_reason=final_resp.get("reason"),
                vlm_attempted=True,
                vlm_outcome=outcome,
                model_name=model_name,
                prompt_version=prompt_version,
                requests_charged=1,
                match_ms=match_ms,
                vlm_ms=vlm_ms,
                total_ms=total_ms,
            )

            try:
                self._commit_final(
                    pk=pk,
                    final_resp=final_resp,
                    details=details,
                    clean_hud=clean_hud,
                    quota_day=quota_day,
                    vlm_outcome=outcome,
                    vlm_attempted=True,
                )
            except sqlite3.Error:
                return plan.finish(error="internal_error")
            return final_resp
        except Exception:
            if not reserved:
                self._delete_unreserved_claim(pk)
            raise
        finally:
            self._release_waiter(pk, waiter)

    def close(self) -> None:
        """Stop idle cleanup, close SQLite connection, and release exclusive directory lock."""
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        if self._idle_thread is not None:
            self._idle_thread.join(timeout=5.0)
            self._idle_thread = None
        self._release_resources()

    def _release_resources(self) -> None:
        with self._db_lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
        if self._lock_fd is not None:
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            except Exception:
                pass
            try:
                os.close(self._lock_fd)
            except Exception:
                pass
            self._lock_fd = None
        if self._resolved_dir is not None:
            with _ACTIVE_DIRS_LOCK:
                _ACTIVE_DIRS.discard(self._resolved_dir)
            self._resolved_dir = None
