"""Tier 2 tests for center-only OpenAI-compatible VLM client (src/vodmark/center_vlm.py)."""

from __future__ import annotations

import base64
import gzip
import io
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from PIL import Image

from vodmark.center_vlm import (
    CENTER_PROMPT_VERSION,
    CenterVlmClient,
    CenterVlmConfig,
    validate_vlm_base_url,
)
from vodmark.store import VlmOutcome, VlmRequest


def _sample_jpeg(width: int = 160, height: int = 40) -> bytes:
    img = Image.new("RGB", (width, height), color=(20, 40, 60))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class _FakeUpstream:
    """Local 127.0.0.1:0 HTTP server for deterministic VLM upstream behavior."""

    def __init__(self, handler_fn):
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._handler_fn = handler_fn

        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b""
                with outer._lock:
                    outer.requests.append(
                        {
                            "path": self.path,
                            "headers": {k.lower(): v for k, v in self.headers.items()},
                            "body": raw,
                        }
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

    def __enter__(self) -> _FakeUpstream:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def _send_json_resp(handler: BaseHTTPRequestHandler, status: int, body: dict[str, Any]) -> None:
    raw = json.dumps(body).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(raw)))
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.wfile.write(raw)


def test_validate_vlm_base_url_rules():
    assert validate_vlm_base_url("http://127.0.0.1:8080/v1") == "http://127.0.0.1:8080/v1"
    assert validate_vlm_base_url("https://api.example.com/v1/") == "https://api.example.com/v1"
    assert validate_vlm_base_url("https://api.example.com/v1/chat/completions") == (
        "https://api.example.com/v1/chat/completions"
    )

    bad_urls = [
        "",
        "   ",
        "/relative/path",
        "ftp://example.com/v1",
        "file:///etc/passwd",
        "http://user:pass@127.0.0.1:8080/v1",
        "https://token@api.example.com/v1",
        "http://127.0.0.1:8080/v1?key=secret",
        "http://127.0.0.1:8080/v1#frag",
        "http://127.0.0.1:8080/v1\r\nX-Injected: 1",
        "http://",
        "http://127.0.0.1:99999/v1",
    ]
    for bad in bad_urls:
        with pytest.raises(ValueError) as exc_info:
            validate_vlm_base_url(bad)
        # Never echo secret/userinfo/query back in error string
        assert "pass" not in str(exc_info.value)
        assert "secret" not in str(exc_info.value)


def test_vlm_config_validation_and_secret_repr():
    cfg = CenterVlmConfig(
        base_url="http://127.0.0.1:8080/v1",
        api_key="fake-center-secret-999",
        model="google/gemini-2.5-flash",
        reasoning_effort="low",
        timeout_sec=10.0,
        max_tokens=512,
    )
    assert "fake-center-secret-999" not in repr(cfg)
    assert "fake-center-secret-999" not in str(cfg)

    with pytest.raises(ValueError):
        CenterVlmConfig(
            base_url="http://127.0.0.1:8080/v1",
            api_key="fake-secret",
            model="bad model with spaces",
        )
    with pytest.raises(ValueError):
        CenterVlmConfig(
            base_url="http://127.0.0.1:8080/v1",
            api_key="fake-secret",
            model="valid/model",
            reasoning_effort="turbo",
        )
    with pytest.raises(ValueError):
        CenterVlmConfig(
            base_url="http://127.0.0.1:8080/v1",
            api_key="bad\r\nkey",
            model="valid/model",
        )


def test_vlm_success_prompt_privacy_and_usage(monkeypatch: pytest.MonkeyPatch):
    # Ensure proxy env vars are completely ignored by the client.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:1")

    content_str = json.dumps(
        {"games": [{"index": 1, "is_lol": True, "champion_en": "Jayce", "champion_zh": "杰斯"}]},
        ensure_ascii=False,
    )

    def handle(handler: BaseHTTPRequestHandler, _raw: bytes) -> None:
        _send_json_resp(
            handler,
            200,
            {
                "choices": [{"message": {"content": content_str}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 25, "total_tokens": 145},
            },
        )

    jpeg = _sample_jpeg()
    with _FakeUpstream(handle) as upstream:
        cfg = CenterVlmConfig(
            base_url=upstream.url,
            api_key="fake-center-key-abc",
            model="test/vlm-1",
            reasoning_effort="minimal",
            timeout_sec=5.0,
            max_tokens=256,
        )
        client = CenterVlmClient(cfg)
        outcome = client(VlmRequest(jpeg=jpeg, rows=1, deadline_monotonic=time.monotonic() + 5.0))

    assert isinstance(outcome, VlmOutcome)
    assert outcome.error is None
    assert outcome.http_status == 200
    assert outcome.content == content_str
    assert outcome.prompt_tokens == 120
    assert outcome.completion_tokens == 25
    assert outcome.total_tokens == 145
    assert outcome.model == "test/vlm-1"
    assert outcome.prompt_version == CENTER_PROMPT_VERSION

    assert len(upstream.requests) == 1
    req = upstream.requests[0]
    assert req["path"] == "/v1/chat/completions"
    assert req["headers"]["authorization"] == "Bearer fake-center-key-abc"
    assert req["headers"].get("accept-encoding") == "identity"

    sent = json.loads(req["body"].decode("utf-8"))
    assert sent["model"] == "test/vlm-1"
    assert sent["temperature"] == 0.0
    assert sent["max_tokens"] == 256
    assert sent["reasoning_effort"] == "minimal"
    assert "tools" not in sent
    assert "tool_choice" not in sent
    assert len(sent["messages"]) == 1
    parts = sent["messages"][0]["content"]
    assert len(parts) == 2
    assert parts[0]["type"] == "text"
    assert "1" in parts[0]["text"]
    assert "zh_CN" in parts[0]["text"] or "Simplified Chinese" in parts[0]["text"]
    assert parts[1]["type"] == "image_url"
    expected_b64 = base64.b64encode(jpeg).decode("ascii")
    assert parts[1]["image_url"]["url"] == f"data:image/jpeg;base64,{expected_b64}"


def test_vlm_502_no_retry_and_no_body_leak():
    def handle(handler: BaseHTTPRequestHandler, _raw: bytes) -> None:
        raw = b"UPSTREAM_SECRET_TRACEBACK_HTML_BODY"
        handler.send_response(502)
        handler.send_header("Content-Type", "text/plain")
        handler.send_header("Content-Length", str(len(raw)))
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.wfile.write(raw)

    with _FakeUpstream(handle) as upstream:
        client = CenterVlmClient(
            CenterVlmConfig(base_url=upstream.url, api_key="fake-key", model="test/m", timeout_sec=5.0)
        )
        outcome = client(VlmRequest(jpeg=_sample_jpeg(), rows=1, deadline_monotonic=time.monotonic() + 5.0))

    assert len(upstream.requests) == 1
    assert outcome.error == "vlm_upstream_502"
    assert outcome.http_status == 502
    assert outcome.content is None


def test_vlm_rejects_302_redirect_without_following():
    redirect_target_hit = threading.Event()

    def target_handle(handler: BaseHTTPRequestHandler, _raw: bytes) -> None:
        redirect_target_hit.set()
        _send_json_resp(handler, 200, {"choices": [{"message": {"content": '{"games":[]}'}}]})

    with _FakeUpstream(target_handle) as target:
        def redirect_handle(handler: BaseHTTPRequestHandler, _raw: bytes) -> None:
            handler.send_response(302)
            handler.send_header("Location", f"{target.url}/chat/completions")
            handler.send_header("Content-Length", "0")
            handler.send_header("Connection", "close")
            handler.end_headers()

        with _FakeUpstream(redirect_handle) as upstream:
            client = CenterVlmClient(
                CenterVlmConfig(base_url=upstream.url, api_key="fake-key", model="test/m", timeout_sec=5.0)
            )
            outcome = client(VlmRequest(jpeg=_sample_jpeg(), rows=1, deadline_monotonic=time.monotonic() + 5.0))

    assert not redirect_target_hit.is_set()
    assert len(upstream.requests) == 1
    assert outcome.error == "vlm_upstream_error"
    assert outcome.http_status == 302
    assert outcome.content is None


def test_vlm_rejects_gzip_encoding_and_oversized_body_and_invalid_json():
    # 1. Reject non-identity Content-Encoding
    def handle_gzip(handler: BaseHTTPRequestHandler, _raw: bytes) -> None:
        raw = gzip.compress(b'{"choices":[{"message":{"content":"{\\"games\\":[]}"}}]}')
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Encoding", "gzip")
        handler.send_header("Content-Length", str(len(raw)))
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.wfile.write(raw)

    with _FakeUpstream(handle_gzip) as upstream:
        client = CenterVlmClient(
            CenterVlmConfig(base_url=upstream.url, api_key="fake-key", model="test/m", timeout_sec=5.0)
        )
        outcome = client(VlmRequest(jpeg=_sample_jpeg(), rows=1, deadline_monotonic=time.monotonic() + 5.0))
    assert outcome.error == "vlm_invalid_response"
    assert outcome.content is None

    # 2. Reject >256 KiB upstream body (even without Content-Length via chunked)
    def handle_oversized(handler: BaseHTTPRequestHandler, _raw: bytes) -> None:
        chunk = b"A" * 16384
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.send_header("Connection", "close")
        handler.end_headers()
        try:
            for _ in range(20):  # 320 KiB > 256 KiB
                handler.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                handler.wfile.flush()
            handler.wfile.write(b"0\r\n\r\n")
        except OSError:
            pass

    with _FakeUpstream(handle_oversized) as upstream:
        client = CenterVlmClient(
            CenterVlmConfig(base_url=upstream.url, api_key="fake-key", model="test/m", timeout_sec=5.0)
        )
        outcome = client(VlmRequest(jpeg=_sample_jpeg(), rows=1, deadline_monotonic=time.monotonic() + 5.0))
    assert outcome.error == "vlm_invalid_response"
    assert outcome.content is None

    # 3. Reject duplicate JSON keys / non-finite / bad usage tokens bounded safely
    def handle_dup_json(handler: BaseHTTPRequestHandler, _raw: bytes) -> None:
        raw = b'{"choices":[{"message":{"content":"{\\"games\\":[]}"}}],"choices":[]}'
        handler.send_response(200)
        handler.send_header("Content-Length", str(len(raw)))
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.wfile.write(raw)

    with _FakeUpstream(handle_dup_json) as upstream:
        client = CenterVlmClient(
            CenterVlmConfig(base_url=upstream.url, api_key="fake-key", model="test/m", timeout_sec=5.0)
        )
        outcome = client(VlmRequest(jpeg=_sample_jpeg(), rows=1, deadline_monotonic=time.monotonic() + 5.0))
    assert outcome.error == "vlm_invalid_response"

    # 4. Out-of-bounds / negative / bool usage tokens are dropped safely (not crashing)
    def handle_bad_usage(handler: BaseHTTPRequestHandler, _raw: bytes) -> None:
        _send_json_resp(
            handler,
            200,
            {
                "choices": [{"message": {"content": '{"games":[]}'}}],
                "usage": {"prompt_tokens": -5, "completion_tokens": True, "total_tokens": 999999999999},
            },
        )

    with _FakeUpstream(handle_bad_usage) as upstream:
        client = CenterVlmClient(
            CenterVlmConfig(base_url=upstream.url, api_key="fake-key", model="test/m", timeout_sec=5.0)
        )
        outcome = client(VlmRequest(jpeg=_sample_jpeg(), rows=1, deadline_monotonic=time.monotonic() + 5.0))
    assert outcome.error is None
    assert outcome.prompt_tokens is None
    assert outcome.completion_tokens is None
    assert outcome.total_tokens is None


def test_vlm_total_deadline_enforced_against_trickling_headers_and_body():
    # Raw TCP server that trickles response headers 1 byte every 0.08s
    def run_trickle_server(mode: str):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(4)
        port = srv.getsockname()[1]
        stop = threading.Event()

        def accept_loop():
            srv.settimeout(0.2)
            while not stop.is_set():
                try:
                    conn, _ = srv.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                try:
                    conn.settimeout(1.0)
                    # Drain request headers/body briefly
                    conn.recv(4096)
                    if mode == "headers":
                        header_bytes = (
                            b"HTTP/1.1 200 OK\r\n"
                            b"Content-Type: application/json\r\n"
                            b"X-Slow-Pad: " + b"a" * 200 + b"\r\n\r\n"
                        )
                        for b in header_bytes:
                            if stop.is_set():
                                break
                            conn.sendall(bytes([b]))
                            time.sleep(0.05)
                    else:
                        body = b'{"choices":[{"message":{"content":"' + b"x" * 20 + b'"}}]}'
                        hdr = (
                            b"HTTP/1.1 200 OK\r\n"
                            b"Content-Type: application/json\r\n"
                            + (b"Connection: close\r\n" if mode == "close" else b"")
                            + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
                        )
                        conn.sendall(hdr)
                        for b in body:
                            if stop.is_set():
                                break
                            conn.sendall(bytes([b]))
                            time.sleep(0.05)
                except OSError:
                    pass
                finally:
                    conn.close()

        t = threading.Thread(target=accept_loop, daemon=True)
        t.start()
        return srv, port, stop, t

    for mode in ("headers", "body", "close"):
        srv, port, stop, t = run_trickle_server(mode)
        try:
            client = CenterVlmClient(
                CenterVlmConfig(
                    base_url=f"http://127.0.0.1:{port}/v1",
                    api_key="fake-key",
                    model="test/m",
                    timeout_sec=5.0,
                )
            )
            t0 = time.monotonic()
            outcome = client(VlmRequest(jpeg=_sample_jpeg(), rows=1, deadline_monotonic=t0 + 0.4))
            elapsed = time.monotonic() - t0
            assert outcome.error == "vlm_timeout", f"mode={mode} got {outcome}"
            assert elapsed < 1.5, f"mode={mode} took too long: {elapsed:.2f}s"
        finally:
            stop.set()
            srv.close()
            t.join(timeout=2.0)
