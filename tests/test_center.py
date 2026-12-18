"""Tier 2 HTTP & subprocess integration tests for VodMark v2 Center (src/vodmark/center.py)."""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from vodmark import icons
from vodmark.center import CenterConfig, CenterHTTPServer, ConfigError, load_center_config
from vodmark.center_vlm import CenterVlmClient, CenterVlmConfig
from vodmark.store import part_key


def _write_synthetic_index(path: Path) -> icons.Index:
    pixels = np.random.default_rng(42).integers(0, 255, (3, 4, 8, 8, 3), dtype=np.uint8)
    idx = icons.Index("15.1.1", ["Sylas", "Jayce", "Jax"], ["塞拉斯", "杰斯", "贾克斯"], pixels)
    np.savez(path, version=idx.version, ids=idx.ids, names=idx.names, icons=idx.icons)
    return idx


def _make_hud_jpeg(index: icons.Index, rows: tuple[int | None, ...], *, secret: bytes = b"EXIF_SECRET_123") -> bytes:
    hud = Image.new("RGB", (800, 200 * len(rows)))
    for pos, hero in enumerate(rows):
        if hero is not None:
            for i, tile in enumerate(index.icons[hero]):
                hud.paste(Image.fromarray(tile).resize((40, 40)), (320 + i * 50, 110 + pos * 200))
    buf = io.BytesIO()
    hud.save(buf, format="JPEG", quality=85, exif=b"Exif\x00\x00" + secret)
    return buf.getvalue() + b"TRAILING_SECRET_456"


def _make_v2_resolve_req(
    index: icons.Index,
    *,
    part_id: str = "part-secret-id-001",
    rows: tuple[int | None, ...] = (0, None),
    timeline_count: int | None = None,
    hud_indices: list[int] | None = None,
) -> dict[str, Any]:
    n_items = timeline_count if timeline_count is not None else len(rows)
    indices = hud_indices if hud_indices is not None else list(range(len(rows)))
    jpeg_b64 = base64.b64encode(_make_hud_jpeg(index, rows)).decode("ascii")
    return {
        "part_id": part_id,
        "profile": "lol",
        "duration_sec": 1200.0,
        "extraction": {
            "version": 2,
            "status": "ready",
            "timeline": [
                {
                    "start_sec": i * 100.0,
                    "end_sec": i * 100.0 + 95.0,
                    "title": "untrusted-title",
                    "continues_from_prev_part": i == 0,
                    "continues_to_next_part": i == n_items - 1,
                }
                for i in range(n_items)
            ],
            "payload": {
                "payload_version": 1,
                "extractor_version": "lol-1",
                "profile": "lol",
                "duration_sec": 1200,
                "hud_jpeg_base64": jpeg_b64,
                "hud_timeline_indices": indices,
            },
        },
    }


def _make_legacy_resolve_req(
    index: icons.Index,
    *,
    part_id: str = "legacy-part-001",
    rows: tuple[int | None, ...] = (0, None),
    duration_sec: float = 0.0,
) -> dict[str, Any]:
    jpeg_b64 = base64.b64encode(_make_hud_jpeg(index, rows)).decode("ascii")
    return {
        "part_id": part_id,
        "profile": "lol",
        "duration_sec": duration_sec,
        "extraction": {
            "schema_version": "1.0",
            "game": "lol",
            "duration_sec": duration_sec,
            "segments": [
                {"index": (i + 1) * 10, "start_sec": i * 100.0, "end_sec": i * 100.0 + 90.0}
                for i in range(len(rows))
            ],
            "hud_strip_segment_indices": [(i + 1) * 10 for i in range(len(rows))],
            "hud_jpeg_base64": jpeg_b64,
        },
    }


class _FakeVlmServer:
    def __init__(self, handler_fn):
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._handler_fn = handler_fn
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n) if n > 0 else b""
                with outer._lock:
                    outer.calls.append(
                        {"path": self.path, "headers": dict(self.headers.items()), "body": raw}
                    )
                outer._handler_fn(self, raw)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=2.0)

    def __enter__(self) -> _FakeVlmServer:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def _reply_vlm(handler: BaseHTTPRequestHandler, status: int, body: dict[str, Any] | bytes) -> None:
    raw = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(raw)))
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.wfile.write(raw)


def _http_post_json(base_url: str, path: str, payload: dict[str, Any] | bytes) -> tuple[int, dict[str, Any]]:
    raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            parsed = {"raw": body}
        return exc.code, parsed


def _http_get_json(base_url: str, path: str) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(f"{base_url}{path}", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _start_center(
    tmp_path: Path,
    *,
    vlm_client: CenterVlmClient | None = None,
    daily_quota: int = 500,
    max_concurrency: int = 4,
    request_timeout_sec: float = 50.0,
    body_read_timeout_sec: float = 5.0,
) -> tuple[CenterHTTPServer, threading.Thread, str, icons.Index]:
    idx_path = tmp_path / "index.npz"
    idx = _write_synthetic_index(idx_path)
    data_dir = tmp_path / "data"
    cfg = CenterConfig(
        host="127.0.0.1",
        port=0,
        index_path=idx_path,
        data_dir=data_dir,
        max_concurrency=max_concurrency,
        daily_quota=daily_quota,
        request_timeout_sec=request_timeout_sec,
    )
    server = CenterHTTPServer(
        cfg,
        vlm_client=vlm_client,
        body_read_timeout_sec=body_read_timeout_sec,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    return server, thread, f"http://127.0.0.1:{port}", idx


def _stop_center(server: CenterHTTPServer, thread: threading.Thread) -> None:
    server.begin_shutdown()
    server.shutdown()
    server.wait_for_active_requests(timeout=5.0)
    server.server_close()
    server.close_resources()
    thread.join(timeout=3.0)


def test_config_strict_validation_and_secret_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    idx_path = tmp_path / "lol.npz"
    _write_synthetic_index(idx_path)
    data_dir = tmp_path / "data"

    # Legacy env keys MUST NOT enable VLM or be inherited
    monkeypatch.setenv("OPENAI_API_KEY", "legacy-openai-secret")
    monkeypatch.setenv("VODMARK_VLM_API_KEY", "legacy-vodmark-secret")
    monkeypatch.setenv("T630_KEYGW_API_KEY", "legacy-keygw-secret")
    monkeypatch.delenv("VODMARK_CENTER_VLM_API_KEY", raising=False)

    cfg = load_center_config(index=str(idx_path), data_dir=str(data_dir))
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 8091
    assert cfg.daily_quota == 500
    assert cfg.timezone == "UTC+08:00"
    assert cfg.vlm is None

    # Config with vlm.enabled=true but missing VODMARK_CENTER_VLM_API_KEY must fail without inheriting legacy keys
    cfg_file = tmp_path / "center.json"
    cfg_file.write_text(
        json.dumps(
            {
                "index": str(idx_path),
                "data_dir": str(data_dir),
                "vlm": {
                    "enabled": True,
                    "base_url": "http://127.0.0.1:8080/v1",
                    "model": "test/vlm",
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError) as exc_info:
        load_center_config(config_path=str(cfg_file))
    assert "legacy-openai-secret" not in str(exc_info.value)
    assert "legacy-vodmark-secret" not in str(exc_info.value)

    # Config containing api_key field must be rejected and never echo the secret
    bad_cfg = tmp_path / "bad.json"
    bad_cfg.write_text(
        json.dumps(
            {
                "index": str(idx_path),
                "data_dir": str(data_dir),
                "vlm": {
                    "enabled": True,
                    "base_url": "http://127.0.0.1:8080/v1",
                    "model": "test/vlm",
                    "api_key": "DO_NOT_LEAK_ME",
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError) as exc_info:
        load_center_config(config_path=str(bad_cfg))
    assert "DO_NOT_LEAK_ME" not in str(exc_info.value)

    # Unknown top-level key rejected
    unknown_cfg = tmp_path / "unknown.json"
    unknown_cfg.write_text(
        json.dumps({"index": str(idx_path), "data_dir": str(data_dir), "extra_field": 1}),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError):
        load_center_config(config_path=str(unknown_cfg))

    # Dedicated center env secret works when explicitly enabled
    monkeypatch.setenv("VODMARK_CENTER_VLM_API_KEY", "fake-dedicated-center-key")
    cfg_enabled = load_center_config(config_path=str(cfg_file))
    assert cfg_enabled.vlm is not None
    assert cfg_enabled.vlm.model == "test/vlm"
    assert "fake-dedicated-center-key" not in repr(cfg_enabled)


def test_health_v1_identify_and_model_disabled_default(tmp_path: Path):
    server, thread, base_url, idx = _start_center(tmp_path)
    try:
        # GET /health
        status, body = _http_get_json(base_url, "/health")
        assert status == 200
        assert body["status"] == "ok"
        assert body["index_version"] == "15.1.1"
        assert body["vlm_enabled"] is False

        # POST /v1/identify exact compatibility (binary JPEG + X-Hud-Rows, no VLM or quota)
        jpeg = _make_hud_jpeg(idx, (0, None))
        req = urllib.request.Request(
            f"{base_url}/v1/identify",
            data=jpeg,
            headers={"Content-Type": "image/jpeg", "X-Hud-Rows": "2"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            assert resp.status == 200
            v1_body = json.loads(resp.read().decode("utf-8"))
        assert v1_body["version"] == "15.1.1"
        assert len(v1_body["games"]) == 1
        assert v1_body["games"][0]["champion_en"] == "Sylas"
        assert v1_body["games"][0]["champion_zh"] == "塞拉斯"
        assert v1_body["remaining"] == [2]
        assert "fallback" in v1_body
        # No quota charged and no parts stored by /v1/identify
        assert server.store.daily_usage()["requests"] == 0
        assert server.store.stats()["parts"] == 0

        # POST /v2/resolve with full icon hit -> completed, 0 VLM
        status, body = _http_post_json(base_url, "/v2/resolve", _make_v2_resolve_req(idx, part_id="p-full", rows=(0, 1)))
        assert status == 200
        assert body["version"] == 2
        assert body["status"] == "completed"
        assert "reason" not in body
        assert [t["title"] for t in body["timeline"]] == ["塞拉斯", "杰斯"]

        # POST /v2/resolve with partial hit and model disabled -> partial/vlm_not_configured
        status, body = _http_post_json(base_url, "/v2/resolve", _make_v2_resolve_req(idx, part_id="p-part", rows=(0, None)))
        assert status == 200
        assert body["status"] == "partial"
        assert body["reason"] == "vlm_not_configured"
        assert [t["title"] for t in body["timeline"]] == ["塞拉斯", None]
    finally:
        _stop_center(server, thread)


def test_v2_partial_hit_remaining_mapping_legacy_hallucination_and_quota(tmp_path: Path):
    responses = [
        # 1. Partial hit on non-contiguous timeline [0, 1, 3] where 0=Sylas, 1=miss, 3=Jax -> VLM gets 1 row for index 1
        {"games": [{"index": 1, "is_lol": True, "champion_en": "Jayce", "champion_zh": "杰斯"}]},
        # 2. Legacy 1.0 request with duration_sec=0
        {"games": [{"index": 1, "is_lol": True, "champion_en": "Jax", "champion_zh": "贾克斯"}]},
        # 3. Hallucination ("苦难同行者") must be rejected while preserving confirmed Sylas hit
        {"games": [{"index": 1, "is_lol": True, "champion_en": "Sylas", "champion_zh": "苦难同行者"}]},
    ]
    call_idx = 0

    def handle(handler: BaseHTTPRequestHandler, _raw: bytes) -> None:
        nonlocal call_idx
        payload = responses[call_idx]
        call_idx += 1
        _reply_vlm(
            handler,
            200,
            {
                "choices": [{"message": {"content": json.dumps(payload, ensure_ascii=False)}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
            },
        )

    with _FakeVlmServer(handle) as upstream:
        vlm = CenterVlmClient(
            CenterVlmConfig(base_url=upstream.url, api_key="fake-key-1", model="test/vlm", timeout_sec=5.0)
        )
        # Quota = 3 so 4th VLM-needing part hits vlm_quota_exceeded
        server, thread, base_url, idx = _start_center(tmp_path, vlm_client=vlm, daily_quota=3)
        try:
            # 1. Non-contiguous mapping: timeline len 4, hud_timeline_indices=[0, 1, 3], rows=(0, None, 2)
            req1 = _make_v2_resolve_req(
                idx,
                part_id="p-noncontig",
                rows=(0, None, 2),
                timeline_count=4,
                hud_indices=[0, 1, 3],
            )
            status, body = _http_post_json(base_url, "/v2/resolve", req1)
            assert status == 200
            assert body["status"] == "partial"
            assert body["reason"] == "partial_hud_missing"
            assert [t["title"] for t in body["timeline"]] == ["塞拉斯", "杰斯", None, "贾克斯"]

            # 2. Legacy 1.0 extraction with duration_sec=0
            status, body = _http_post_json(base_url, "/v2/resolve", _make_legacy_resolve_req(idx, part_id="p-legacy"))
            assert status == 200
            assert body["status"] == "completed"
            assert [t["title"] for t in body["timeline"]] == ["塞拉斯", "贾克斯"]

            # 3. Hallucination rejected, confirmed hit preserved
            status, body = _http_post_json(base_url, "/v2/resolve", _make_v2_resolve_req(idx, part_id="p-halluc", rows=(0, None)))
            assert status == 200
            assert body["status"] == "partial"
            assert body["reason"] == "vlm_validation_rejected"
            assert [t["title"] for t in body["timeline"]] == ["塞拉斯", None]

            # 4. Daily quota exhausted (3 used) -> no 4th VLM call, confirmed hit preserved
            status, body = _http_post_json(base_url, "/v2/resolve", _make_v2_resolve_req(idx, part_id="p-quota", rows=(0, None)))
            assert status == 200
            assert body["status"] == "partial"
            assert body["reason"] == "vlm_quota_exceeded"
            assert [t["title"] for t in body["timeline"]] == ["塞拉斯", None]
            assert len(upstream.calls) == 3
        finally:
            _stop_center(server, thread)


def test_concurrent_duplicate_dedup_and_upstream_502(tmp_path: Path):
    entered = threading.Event()
    release = threading.Event()

    def handle(handler: BaseHTTPRequestHandler, _raw: bytes) -> None:
        entered.set()
        release.wait(timeout=3.0)
        _reply_vlm(handler, 502, b"BAD_GATEWAY_UPSTREAM_BODY_SECRET")

    with _FakeVlmServer(handle) as upstream:
        vlm = CenterVlmClient(
            CenterVlmConfig(base_url=upstream.url, api_key="fake-key-2", model="test/vlm", timeout_sec=5.0)
        )
        server, thread, base_url, idx = _start_center(tmp_path, vlm_client=vlm)
        try:
            req = _make_v2_resolve_req(idx, part_id="p-dup-502", rows=(0, None))
            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(_http_post_json, base_url, "/v2/resolve", req)
                assert entered.wait(timeout=3.0)
                f2 = pool.submit(_http_post_json, base_url, "/v2/resolve", req)
                time.sleep(0.1)
                release.set()
                r1 = f1.result(timeout=5.0)
                r2 = f2.result(timeout=5.0)

            assert len(upstream.calls) == 1
            assert r1 == r2
            assert r1[0] == 200
            assert r1[1]["status"] == "partial"
            assert r1[1]["reason"] == "vlm_upstream_502"
            assert [t["title"] for t in r1[1]["timeline"]] == ["塞拉斯", None]
            assert "BAD_GATEWAY_UPSTREAM_BODY_SECRET" not in json.dumps(r1[1])
        finally:
            _stop_center(server, thread)


def test_malformed_framing_oversized_and_trickle_body(tmp_path: Path):
    server, thread, base_url, idx = _start_center(tmp_path, body_read_timeout_sec=0.35)
    port = server.server_address[1]
    try:
        # 1. Oversized > 768 KiB -> 413 immediately without draining body
        with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
            sock.sendall(
                f"POST /v2/resolve HTTP/1.1\r\n"
                f"Host: 127.0.0.1\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {768 * 1024 + 10}\r\n"
                f"Connection: close\r\n\r\n".encode("ascii")
            )
            resp = sock.recv(4096)
        assert b" 413 " in resp.splitlines()[0]

        # 2. Invalid JSON -> 400
        status, _ = _http_post_json(base_url, "/v2/resolve", b"{not-json")
        assert status == 400

        # 3. Invalid payload semantics -> HTTP 200 failed/invalid_payload
        status, body = _http_post_json(base_url, "/v2/resolve", {"part_id": "p1", "profile": "lol", "duration_sec": 10, "extraction": {"version": 99}})
        assert status == 200
        assert body["status"] == "failed"
        assert body["reason"] == "invalid_payload"

        # 4. Malformed framing: Transfer-Encoding chunked rejected with 400
        with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
            sock.sendall(
                b"POST /v2/resolve HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Transfer-Encoding: chunked\r\n"
                b"Connection: close\r\n\r\n"
                b"2\r\n{}\r\n0\r\n\r\n"
            )
            resp = sock.recv(4096)
        assert b" 400 " in resp.splitlines()[0]

        # 5. Duplicate Content-Length rejected with 400
        with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
            sock.sendall(
                b"POST /v2/resolve HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Length: 2\r\n"
                b"Content-Length: 2\r\n"
                b"Connection: close\r\n\r\n{}"
            )
            resp = sock.recv(4096)
        assert b" 400 " in resp.splitlines()[0]

        # 6. Slow trickle body exceeds body_read_timeout_sec -> 400
        with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
            sock.sendall(
                b"POST /v2/resolve HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Length: 100\r\n"
                b"Connection: close\r\n\r\n{"
            )
            time.sleep(0.5)
            resp = sock.recv(4096)
        assert b" 400 " in resp.splitlines()[0]
    finally:
        _stop_center(server, thread)


def test_logs_and_persisted_privacy(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.INFO)
    secret_key = "fake-privacy-key-xyz987"
    raw_part_id = "sensitive-room-42-part-secret"

    def handle(handler: BaseHTTPRequestHandler, _raw: bytes) -> None:
        _reply_vlm(handler, 502, b"UPSTREAM_ERROR_BODY_SECRET_TOKEN")

    with _FakeVlmServer(handle) as upstream:
        vlm = CenterVlmClient(
            CenterVlmConfig(base_url=upstream.url, api_key=secret_key, model="test/vlm", timeout_sec=5.0)
        )
        server, thread, base_url, idx = _start_center(tmp_path, vlm_client=vlm)
        try:
            req = _make_v2_resolve_req(idx, part_id=raw_part_id, rows=(0, None))
            status, body = _http_post_json(base_url, "/v2/resolve", req)
            assert status == 200
            assert body["status"] == "partial"
            assert body["reason"] == "vlm_upstream_502"
        finally:
            _stop_center(server, thread)

    # Check logs contain zero secrets, zero raw part_id, zero upstream body
    all_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert secret_key not in all_logs
    assert raw_part_id not in all_logs
    assert "Authorization" not in all_logs
    assert "UPSTREAM_ERROR_BODY_SECRET_TOKEN" not in all_logs

    # Check persisted SQLite DB contains zero raw part_id, zero API key, zero EXIF/trailing secrets
    conn = sqlite3.connect(str(tmp_path / "data" / "center.db"))
    try:
        row = conn.execute(
            "SELECT part_key, final_json, details_json, hud_jpeg FROM parts"
        ).fetchone()
        assert row is not None
        pk, final_json, details_json, hud_jpeg = row
        assert pk == part_key(raw_part_id)
        for text in (pk, final_json or "", details_json or ""):
            assert raw_part_id not in text
            assert secret_key not in text
            assert "UPSTREAM_ERROR_BODY_SECRET_TOKEN" not in text
        assert hud_jpeg is not None
        assert b"EXIF_SECRET_123" not in hud_jpeg
        assert b"TRAILING_SECRET_456" not in hud_jpeg
    finally:
        conn.close()


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_health(base_url: str, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            st, body = _http_get_json(base_url, "/health")
            if st == 200 and body.get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.05)
    raise AssertionError("center subprocess did not become healthy in time")


def test_cli_subprocess_restart_replay_and_sigterm_cleanup(tmp_path: Path):
    idx_path = tmp_path / "lol.npz"
    idx = _write_synthetic_index(idx_path)
    data_dir = tmp_path / "center_data"
    cfg_path = tmp_path / "center.json"

    def handle(handler: BaseHTTPRequestHandler, _raw: bytes) -> None:
        _reply_vlm(
            handler,
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"games": [{"index": 1, "is_lol": True, "champion_en": "Jayce", "champion_zh": "杰斯"}]},
                                ensure_ascii=False,
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
            },
        )

    with _FakeVlmServer(handle) as upstream:
        cfg_path.write_text(
            json.dumps(
                {
                    "index": str(idx_path),
                    "data_dir": str(data_dir),
                    "vlm": {
                        "enabled": True,
                        "base_url": upstream.url,
                        "model": "test/vlm-subproc",
                    },
                }
            ),
            encoding="utf-8",
        )
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(tmp_path),
            "TMPDIR": str(tmp_path),
            "PYTHONDONTWRITEBYTECODE": "1",
            "VODMARK_CENTER_VLM_API_KEY": "fake-subproc-key-007",
        }
        req = _make_v2_resolve_req(idx, part_id="p-restart-replay", rows=(0, None))

        # Run 1: resolve via VLM, then SIGTERM cleanly
        port1 = _pick_free_port()
        proc1 = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "vodmark.cli",
                "center",
                "--host",
                "127.0.0.1",
                "--port",
                str(port1),
                "--config",
                str(cfg_path),
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            base1 = f"http://127.0.0.1:{port1}"
            _wait_health(base1)
            st1, body1 = _http_post_json(base1, "/v2/resolve", req)
            assert st1 == 200
            assert body1["status"] == "completed"
            assert [t["title"] for t in body1["timeline"]] == ["塞拉斯", "杰斯"]
            assert len(upstream.calls) == 1
        finally:
            proc1.send_signal(signal.SIGTERM)
            out1, err1 = proc1.communicate(timeout=10.0)
        assert proc1.returncode == 0
        assert "fake-subproc-key-007" not in out1
        assert "fake-subproc-key-007" not in err1

        # Run 2: restart on same data_dir (lock was released!) and replay without calling VLM
        port2 = _pick_free_port()
        proc2 = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "vodmark.cli",
                "center",
                "--host",
                "127.0.0.1",
                "--port",
                str(port2),
                "--config",
                str(cfg_path),
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            base2 = f"http://127.0.0.1:{port2}"
            _wait_health(base2)
            st2, body2 = _http_post_json(base2, "/v2/resolve", req)
            assert st2 == 200
            assert body2 == body1
            assert len(upstream.calls) == 1  # Replayed from SQLite, no second VLM call
        finally:
            proc2.send_signal(signal.SIGTERM)
            proc2.communicate(timeout=10.0)
        assert proc2.returncode == 0


def test_v2_upstream_redirect_timeout_invalid_output_preserve_hits(tmp_path: Path):
    mode = {"current": "redirect"}

    def handle(handler: BaseHTTPRequestHandler, _raw: bytes) -> None:
        cur = mode["current"]
        if cur == "redirect":
            handler.send_response(302)
            handler.send_header("Location", "http://127.0.0.1:1/never")
            handler.send_header("Content-Length", "0")
            handler.send_header("Connection", "close")
            handler.end_headers()
        elif cur == "slow":
            time.sleep(0.8)
            _reply_vlm(handler, 200, {"choices": [{"message": {"content": '{"games":[]}'}}]})
        elif cur == "invalid_model_out":
            _reply_vlm(handler, 200, {"choices": [{"message": {"content": "not valid json at all"}}]})

    with _FakeVlmServer(handle) as upstream:
        vlm = CenterVlmClient(
            CenterVlmConfig(base_url=upstream.url, api_key="fake-key-err", model="test/vlm", timeout_sec=0.3)
        )
        server, thread, base_url, idx = _start_center(tmp_path, vlm_client=vlm)
        try:
            # 1. 302 redirect -> partial/vlm_upstream_error, confirmed hit preserved, no retry
            st, body = _http_post_json(base_url, "/v2/resolve", _make_v2_resolve_req(idx, part_id="p-302", rows=(0, None)))
            assert st == 200
            assert body["status"] == "partial"
            assert body["reason"] == "vlm_upstream_error"
            assert [t["title"] for t in body["timeline"]] == ["塞拉斯", None]

            # 2. Slow upstream -> partial/vlm_timeout, confirmed hit preserved, no retry
            mode["current"] = "slow"
            st, body = _http_post_json(base_url, "/v2/resolve", _make_v2_resolve_req(idx, part_id="p-slow", rows=(0, None)))
            assert st == 200
            assert body["status"] == "partial"
            assert body["reason"] == "vlm_timeout"
            assert [t["title"] for t in body["timeline"]] == ["塞拉斯", None]

            # 3. Invalid model JSON output -> partial/vlm_invalid_response, confirmed hit preserved
            mode["current"] = "invalid_model_out"
            st, body = _http_post_json(base_url, "/v2/resolve", _make_v2_resolve_req(idx, part_id="p-badout", rows=(0, None)))
            assert st == 200
            assert body["status"] == "partial"
            assert body["reason"] == "vlm_invalid_response"
            assert [t["title"] for t in body["timeline"]] == ["塞拉斯", None]

            assert len(upstream.calls) == 3
        finally:
            _stop_center(server, thread)


def test_cli_preserves_legacy_commands_and_protects_secrets_on_bad_startup(tmp_path: Path):
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
        "VODMARK_CENTER_VLM_API_KEY": "fake-secret-must-not-leak-on-error",
    }
    # 1. Legacy CLI commands preserved
    help_res = subprocess.run(
        [sys.executable, "-m", "vodmark.cli", "--help"],
        env=env,
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert help_res.returncode == 0
    for cmd in ("analyze", "extract", "identify", "serve", "center"):
        assert cmd in help_res.stdout

    # 2. python -m vodmark.icons preserved
    icons_help = subprocess.run(
        [sys.executable, "-m", "vodmark.icons", "--help"],
        env=env,
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert icons_help.returncode == 0
    assert "build" in icons_help.stdout and "serve" in icons_help.stdout

    # 3. Invalid startup config with secret in env + secret in bad JSON never leaks either
    bad_cfg = tmp_path / "bad_center.json"
    bad_cfg.write_text('{"vlm": {"api_key": "INLINE_SECRET_999", broken', encoding="utf-8")
    bad_res = subprocess.run(
        [sys.executable, "-m", "vodmark.cli", "center", "--config", str(bad_cfg)],
        env=env,
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert bad_res.returncode != 0
    combined = bad_res.stdout + bad_res.stderr
    assert "fake-secret-must-not-leak-on-error" not in combined
    assert "INLINE_SECRET_999" not in combined


def test_node_to_center_roundtrip(tmp_path: Path):
    """Pass unmodified node responses through the Lubic envelope on loopback."""
    import shutil
    from contextlib import ExitStack
    from unittest.mock import Mock

    from vodmark.server import VodmarkHTTPServer

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("requires ffmpeg and ffprobe")

    def answer(handler, _raw):
        game = dict(index=1, is_lol=True, champion_en="Jayce", champion_zh="杰斯")
        content = json.dumps({"games": [game]})
        _reply_vlm(handler, 200, {"choices": [{"message": {"content": content}}]})

    with ExitStack() as stack:
        upstream = stack.enter_context(_FakeVlmServer(answer))
        client = CenterVlmClient(CenterVlmConfig(base_url=upstream.url, api_key="fake", model="mock"))
        center, worker, url, index = _start_center(tmp_path, vlm_client=client)
        stack.callback(_stop_center, center, worker)

        # Two HUD runs separated by a blank interval. Only the first has QWER icons.
        rec = tmp_path / "rec"
        rec.mkdir()
        frame = Image.new("RGB", (1600, 900))
        frame.paste((20, 200, 30), (600, 830, 900, 850))
        for i, tile in enumerate(index.icons[0]):
            frame.paste(Image.fromarray(tile).resize((48, 48)), (718 + 60 * i, 777))
        frame.save(rec / "hud.png")
        video = rec / "part.mp4"
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-loop", "1", "-framerate", "1",
            "-i", str(rec / "hud.png"), "-t", "840", "-vf",
            "drawbox=0:0:iw:ih:black:fill:enable='between(t,300,450)',"
            "drawbox=710:770:240:58:black:fill:enable='gt(t,450)'",
            "-c:v", "mpeg4", "-q:v", "2", str(video),
        ], check=True, timeout=20)

        ocr = Mock()
        ocr.read_clock.return_value = None
        node = stack.enter_context(VodmarkHTTPServer(("127.0.0.1", 0), allowed_dir=rec, ocr_backend=ocr))
        thread = threading.Thread(target=node.serve_forever, daemon=True)
        thread.start()
        stack.callback(thread.join, 3)
        stack.callback(node.shutdown)
        node_url = f"http://127.0.0.1:{node.server_port}"

        for version, field in (("v2", "profile"), ("v1", "game")):
            status, extraction = _http_post_json(
                node_url, f"/{version}/extract", {"video_path": str(video), field: "lol"})
            assert status == 200
            segments = extraction["timeline" if version == "v2" else "segments"]
            assert len(segments) == 2 and segments[0]["end_sec"] < segments[1]["start_sec"]
            probe = dict(part_id=version, profile="lol", duration_sec=840, extraction=extraction)
            assert len(json.dumps(probe).encode()) <= 768 * 1024
            status, result = _http_post_json(url, "/v2/resolve", probe)
            assert status == 200 and result["status"] == "completed", result
            assert [s["title"] for s in result["timeline"]] == ["塞拉斯", "杰斯"]
            for before, after in zip(segments, result["timeline"]):
                for key in ("start_sec", "end_sec", "continues_from_prev_part", "continues_to_next_part"):
                    assert before[key] == after[key]
            assert _http_post_json(url, "/v2/resolve", probe) == (status, result)
            assert len(upstream.calls) == (1 if version == "v2" else 2)
            # The model must receive just the second row, without the first row's icons.
            parts = json.loads(upstream.calls[-1]["body"])["messages"][0]["content"]
            jpeg = base64.b64decode(parts[1]["image_url"]["url"].split(",", 1)[1])
            with Image.open(io.BytesIO(jpeg)) as missed:
                assert missed.size == (672, 171)
                assert missed.crop((270, 48, 498, 96)).convert("L").getextrema()[1] < 30

        # Send the old node's actual JPEG to the legacy icon-only endpoint.
        req = urllib.request.Request(f"{url}/v1/identify", base64.b64decode(extraction["hud_jpeg_base64"]),
                                     headers={"X-Hud-Rows": "2", "Content-Type": "image/jpeg"})
        with urllib.request.urlopen(req, timeout=5) as response:
            assert json.load(response)["remaining"] == [2]
        assert len(upstream.calls) == center.store.daily_usage()["requests"] == 2
