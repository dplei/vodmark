"""VodMark v2 Central HTTP resolution service (Stage 2C).

Exposes:
- GET  /health
- POST /v1/identify  (exact legacy binary JPEG + X-Hud-Rows compatibility; no VLM/quota)
- POST /v2/resolve   (parse_request -> CenterStore.resolve -> Resolver + optional CenterVlmClient)
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import signal
import socket
import threading
import time
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import cv2
from PIL import Image

from vodmark import __version__, icons
from vodmark.center_vlm import (
    CENTER_PROMPT_VERSION,
    CENTER_VLM_API_KEY_ENV,
    CenterVlmClient,
    CenterVlmConfig,
    validate_model_id,
    validate_vlm_base_url,
)
from vodmark.contract import (
    MAX_HUD_JPEG_BYTES,
    VOD_CONTRACT_VERSION,
    encode_v2_json,
    parse_strict_json,
)
from vodmark.resolve import MAX_REQUEST_BYTES, RequestError, Resolver, parse_request
from vodmark.store import (
    DEFAULT_DAILY_QUOTA,
    DEFAULT_TIMEZONE,
    CenterStore,
    parse_timezone,
    part_key,
)

logger = logging.getLogger("vodmark.center")

DEFAULT_CENTER_HOST = "127.0.0.1"
DEFAULT_CENTER_PORT = 8091
DEFAULT_CENTER_CONCURRENCY = 4
DEFAULT_REQUEST_TIMEOUT_SEC = 50.0
DEFAULT_PERSIST_MARGIN_SEC = 2.0
_MAX_CONFIG_BYTES = 64 * 1024
_DIGITS_RE = re.compile(r"^[0-9]+\Z")

_ALLOWED_CONFIG_KEYS = frozenset(
    {
        "host",
        "port",
        "index",
        "data_dir",
        "max_concurrency",
        "max_inflight",
        "max_connections",
        "request_timeout_sec",
        "daily_quota",
        "timezone",
        "vlm",
    }
)
_ALLOWED_VLM_KEYS = frozenset(
    {
        "enabled",
        "base_url",
        "model",
        "reasoning_effort",
        "timeout_sec",
        "max_tokens",
    }
)

_TOO_MANY_CONNECTIONS_BODY = b'{"error":"service_unavailable"}'
_TOO_MANY_CONNECTIONS_RESPONSE = (
    b"HTTP/1.1 503 Service Unavailable\r\n"
    b"Content-Type: application/json; charset=utf-8\r\n"
    + f"Content-Length: {len(_TOO_MANY_CONNECTIONS_BODY)}\r\n".encode("ascii")
    + b"Connection: close\r\n\r\n"
    + _TOO_MANY_CONNECTIONS_BODY
)


class ConfigError(ValueError):
    """Safe configuration validation error (never contains secrets or raw config text)."""


class _BodyReadTimeoutError(TimeoutError):
    pass


class _IncompleteBodyError(ValueError):
    pass


@dataclass(frozen=True)
class CenterConfig:
    host: str = DEFAULT_CENTER_HOST
    port: int = DEFAULT_CENTER_PORT
    index_path: Path = Path()
    data_dir: Path = Path()
    max_concurrency: int = DEFAULT_CENTER_CONCURRENCY
    max_inflight: int | None = None
    max_connections: int | None = None
    request_timeout_sec: float = DEFAULT_REQUEST_TIMEOUT_SEC
    daily_quota: int = DEFAULT_DAILY_QUOTA
    timezone: str = DEFAULT_TIMEZONE
    vlm: CenterVlmConfig | None = None


def _require_pos_int(val: Any, name: str, *, allow_zero: bool = False, max_val: int | None = None) -> int:
    if type(val) is not int:
        raise ConfigError(f"{name} must be an integer")
    if allow_zero:
        if val < 0:
            raise ConfigError(f"{name} must be >= 0")
    else:
        if val <= 0:
            raise ConfigError(f"{name} must be >= 1")
    if max_val is not None and val > max_val:
        raise ConfigError(f"{name} exceeds maximum {max_val}")
    return val


def _require_nonempty_str(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val.strip() or "\x00" in val:
        raise ConfigError(f"{name} must be a non-empty string")
    return val.strip()


def load_center_config(
    *,
    config_path: str | Path | None = None,
    host: str | None = None,
    port: int | None = None,
    index: str | Path | None = None,
    data_dir: str | Path | None = None,
    max_concurrency: int | None = None,
    env: dict[str, str] | None = None,
) -> CenterConfig:
    """Load and strictly validate trusted center config JSON + CLI overrides.

    Model is disabled by default; dedicated env secret VODMARK_CENTER_VLM_API_KEY
    is read ONLY when vlm.enabled is explicitly true.
    """
    raw_cfg: dict[str, Any] = {}
    if config_path is not None:
        p = Path(config_path)
        try:
            data = p.read_bytes()
        except OSError:
            raise ConfigError("Unable to read center config file.") from None
        if len(data) > _MAX_CONFIG_BYTES:
            raise ConfigError("Center config file exceeds 64 KiB limit.")
        try:
            parsed = parse_strict_json(data)
        except (ValueError, UnicodeDecodeError):
            # Never echo raw JSON text in case a user accidentally placed secrets in config.
            raise ConfigError("Center config file is not valid strict JSON.") from None
        if not isinstance(parsed, dict):
            raise ConfigError("Center config root must be a JSON object.")
        unknown = set(parsed.keys()) - _ALLOWED_CONFIG_KEYS
        if unknown:
            raise ConfigError("Center config contains unsupported fields.")
        raw_cfg = parsed

    eff_host = _require_nonempty_str(
        host if host is not None else raw_cfg.get("host", DEFAULT_CENTER_HOST), "host"
    )
    eff_port = _require_pos_int(
        port if port is not None else raw_cfg.get("port", DEFAULT_CENTER_PORT),
        "port",
        allow_zero=True,
        max_val=65535,
    )

    raw_index = str(index) if index is not None else raw_cfg.get("index")
    if raw_index is None:
        raise ConfigError("Missing required --index (or config 'index').")
    eff_index = Path(_require_nonempty_str(raw_index, "index"))

    raw_data_dir = str(data_dir) if data_dir is not None else raw_cfg.get("data_dir")
    if raw_data_dir is None:
        raise ConfigError("Missing required --data-dir (or config 'data_dir').")
    eff_data_dir = Path(_require_nonempty_str(raw_data_dir, "data_dir"))

    eff_conc = _require_pos_int(
        max_concurrency if max_concurrency is not None else raw_cfg.get("max_concurrency", DEFAULT_CENTER_CONCURRENCY),
        "max_concurrency",
        max_val=64,
    )
    eff_inflight: int | None = None
    if "max_inflight" in raw_cfg and raw_cfg["max_inflight"] is not None:
        eff_inflight = _require_pos_int(raw_cfg["max_inflight"], "max_inflight", max_val=512)
    eff_conns: int | None = None
    if "max_connections" in raw_cfg and raw_cfg["max_connections"] is not None:
        eff_conns = _require_pos_int(raw_cfg["max_connections"], "max_connections", max_val=1024)

    req_timeout = raw_cfg.get("request_timeout_sec", DEFAULT_REQUEST_TIMEOUT_SEC)
    if (
        not isinstance(req_timeout, (int, float))
        or isinstance(req_timeout, bool)
        or not math.isfinite(float(req_timeout))
        or float(req_timeout) <= 0.0
        or float(req_timeout) > 55.0
    ):
        raise ConfigError("request_timeout_sec must be a finite number in (0, 55]")
    eff_req_timeout = float(req_timeout)

    eff_quota = _require_pos_int(
        raw_cfg.get("daily_quota", DEFAULT_DAILY_QUOTA),
        "daily_quota",
        allow_zero=True,
        max_val=1_000_000,
    )

    eff_tz = _require_nonempty_str(raw_cfg.get("timezone", DEFAULT_TIMEZONE), "timezone")
    try:
        parse_timezone(eff_tz)
    except ValueError:
        raise ConfigError("timezone is invalid or unknown") from None

    vlm_cfg: CenterVlmConfig | None = None
    if "vlm" in raw_cfg and raw_cfg["vlm"] is not None:
        vlm_obj = raw_cfg["vlm"]
        if not isinstance(vlm_obj, dict):
            raise ConfigError("vlm must be a JSON object")
        unknown_vlm = set(vlm_obj.keys()) - _ALLOWED_VLM_KEYS
        if unknown_vlm:
            raise ConfigError("vlm config contains unsupported fields (secrets must use env)")
        enabled = vlm_obj.get("enabled", False)
        if type(enabled) is not bool:
            raise ConfigError("vlm.enabled must be a boolean")

        # Validate optional fields even when disabled so broken config fails fast.
        if "base_url" in vlm_obj and vlm_obj["base_url"] is not None:
            try:
                validate_vlm_base_url(vlm_obj["base_url"])
            except ValueError as exc:
                raise ConfigError(str(exc)) from None
        if "model" in vlm_obj and vlm_obj["model"] is not None:
            try:
                validate_model_id(vlm_obj["model"])
            except ValueError as exc:
                raise ConfigError(str(exc)) from None

        if enabled:
            env_map = env if env is not None else os.environ
            api_key = env_map.get(CENTER_VLM_API_KEY_ENV, "")
            if not api_key or not api_key.strip():
                raise ConfigError(f"VLM is enabled but {CENTER_VLM_API_KEY_ENV} is not set")
            if "base_url" not in vlm_obj or vlm_obj["base_url"] is None:
                raise ConfigError("vlm.base_url is required when vlm.enabled is true")
            if "model" not in vlm_obj or vlm_obj["model"] is None:
                raise ConfigError("vlm.model is required when vlm.enabled is true")
            try:
                vlm_cfg = CenterVlmConfig(
                    base_url=vlm_obj["base_url"],
                    api_key=api_key,
                    model=vlm_obj["model"],
                    reasoning_effort=vlm_obj.get("reasoning_effort"),
                    timeout_sec=vlm_obj.get("timeout_sec", 30.0),
                    max_tokens=vlm_obj.get("max_tokens", 512),
                )
            except ValueError as exc:
                raise ConfigError(str(exc)) from None

    return CenterConfig(
        host=eff_host,
        port=eff_port,
        index_path=eff_index,
        data_dir=eff_data_dir,
        max_concurrency=eff_conc,
        max_inflight=eff_inflight,
        max_connections=eff_conns,
        request_timeout_sec=eff_req_timeout,
        daily_quota=eff_quota,
        timezone=eff_tz,
        vlm=vlm_cfg,
    )


def _failed_v2(reason: str) -> dict[str, Any]:
    return {
        "version": VOD_CONTRACT_VERSION,
        "status": "failed",
        "reason": reason,
        "timeline": [],
    }


class CenterHTTPServer(ThreadingHTTPServer):
    """Threaded stdlib HTTP server for VodMark v2 Center."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        config: CenterConfig,
        *,
        vlm_client: CenterVlmClient | None = None,
        header_read_timeout_sec: float = 5.0,
        body_read_timeout_sec: float = 10.0,
        write_timeout_sec: float = 10.0,
    ) -> None:
        self.config = config
        self.header_read_timeout_sec = float(header_read_timeout_sec)
        self.body_read_timeout_sec = float(body_read_timeout_sec)
        self.write_timeout_sec = float(write_timeout_sec)
        self.request_timeout_sec = float(config.request_timeout_sec)

        eff_inflight = config.max_inflight if config.max_inflight is not None else max(8, config.max_concurrency * 4)
        eff_conns = config.max_connections if config.max_connections is not None else max(32, eff_inflight * 2)
        self.concurrency_sem = threading.Semaphore(config.max_concurrency)
        self.inflight_sem = threading.Semaphore(eff_inflight)
        self._conn_sem = threading.Semaphore(eff_conns)

        self.shutting_down = threading.Event()
        self._active_requests = 0
        self._active_cond = threading.Condition()

        cv2.setNumThreads(1)
        try:
            loaded_index = icons.load(config.index_path)
            self.resolver = Resolver(loaded_index)
        except Exception:
            raise ConfigError("Failed to load or validate offline icon index.") from None

        self.vlm_client: CenterVlmClient | None = (
            vlm_client
            if vlm_client is not None
            else (CenterVlmClient(config.vlm) if config.vlm is not None else None)
        )

        self.store = CenterStore(
            config.data_dir,
            daily_quota=config.daily_quota,
            tz=config.timezone,
        )
        try:
            super().__init__((config.host, config.port), CenterRequestHandler)
        except Exception:
            self.store.close()
            raise

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._conn_sem.acquire(blocking=False):
            try:
                request.settimeout(1.0)
                request.sendall(_TOO_MANY_CONNECTIONS_RESPONSE)
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._conn_sem.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._conn_sem.release()

    def _enter_request(self) -> None:
        with self._active_cond:
            self._active_requests += 1

    def _exit_request(self) -> None:
        with self._active_cond:
            self._active_requests = max(0, self._active_requests - 1)
            if self._active_requests == 0:
                self._active_cond.notify_all()

    def wait_for_active_requests(self, timeout: float = 10.0) -> bool:
        deadline = time.monotonic() + max(0.0, timeout)
        with self._active_cond:
            while self._active_requests > 0:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return False
                self._active_cond.wait(timeout=rem)
            return True

    def begin_shutdown(self) -> None:
        self.shutting_down.set()

    def close_resources(self) -> None:
        self.store.close()


class CenterRequestHandler(BaseHTTPRequestHandler):
    server: CenterHTTPServer  # type: ignore[assignment]

    def setup(self) -> None:
        super().setup()
        try:
            self.connection.settimeout(self.server.header_read_timeout_sec)
        except OSError:
            pass

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress default stdlib request line logging to avoid leaking query/header artifacts.
        return

    def _write_all_with_deadline(self, data: bytes, timeout_sec: float) -> None:
        deadline = time.monotonic() + max(0.1, timeout_sec)
        view = memoryview(data)
        sent = 0
        total = len(data)
        try:
            while sent < total:
                left = deadline - time.monotonic()
                if left <= 0.0:
                    raise TimeoutError("Response write timed out.")
                self.connection.settimeout(left)
                n = self.connection.send(view[sent:])
                if n <= 0:
                    raise BrokenPipeError("Connection closed during write.")
                sent += n
        finally:
            try:
                self.connection.settimeout(None)
            except OSError:
                pass

    def _send_json_bytes(self, status: int, raw: bytes, *, deadline: float | None = None) -> None:
        write_budget = self.server.write_timeout_sec
        if deadline is not None:
            write_budget = min(write_budget, max(0.5, deadline - time.monotonic()))
        reason = HTTPStatus(status).phrase
        header = (
            f"HTTP/1.0 {int(status)} {reason}\r\n"
            f"Content-Type: application/json; charset=utf-8\r\n"
            f"Content-Length: {len(raw)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        self.close_connection = True
        try:
            self._write_all_with_deadline(header + raw, write_budget)
        except OSError:
            pass

    def _send_json(self, status: int, body: dict[str, Any], *, deadline: float | None = None) -> None:
        self._send_json_bytes(status, encode_v2_json(body), deadline=deadline)

    def _parse_strict_content_length(self, max_bytes: int) -> tuple[int | None, int | None]:
        """Validate strict HTTP framing. Returns (content_length, error_http_status)."""
        if self.headers.get_all("Transfer-Encoding"):
            return None, int(HTTPStatus.BAD_REQUEST)
        cl_values = self.headers.get_all("Content-Length")
        if not cl_values or len(cl_values) != 1:
            return None, int(HTTPStatus.BAD_REQUEST)
        cl_text = cl_values[0].strip()
        if not _DIGITS_RE.match(cl_text):
            return None, int(HTTPStatus.BAD_REQUEST)
        length = int(cl_text)
        if length > max_bytes:
            return None, int(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        return length, None

    def _read_body_with_deadline(self, content_length: int, timeout_sec: float) -> bytes:
        deadline = time.monotonic() + max(0.0, timeout_sec)
        chunks: list[bytes] = []
        remaining = content_length
        try:
            while remaining > 0:
                left = deadline - time.monotonic()
                if left <= 0.0:
                    raise _BodyReadTimeoutError("Request body read timed out.")
                self.connection.settimeout(left)
                try:
                    chunk = self.rfile.read1(remaining)  # type: ignore[attr-defined]
                except (TimeoutError, socket.timeout) as exc:
                    raise _BodyReadTimeoutError("Request body read timed out.") from exc
                if not chunk:
                    raise _IncompleteBodyError("Incomplete request body.")
                chunks.append(chunk)
                remaining -= len(chunk)
        finally:
            try:
                self.connection.settimeout(None)
            except OSError:
                pass
        return b"".join(chunks)

    def _acquire_work_slot(self, deadline: float) -> str:
        """Wait for concurrency_sem while respecting shutdown and deadline.

        Returns 'acquired', 'shutdown', or 'timeout'.
        """
        while True:
            if self.server.shutting_down.is_set():
                return "shutdown"
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                return "timeout"
            if self.server.concurrency_sem.acquire(timeout=min(0.05, rem)):
                if self.server.shutting_down.is_set():
                    self.server.concurrency_sem.release()
                    return "shutdown"
                return "acquired"

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path != "/health":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return
        if self.server.shutting_down.is_set() or not self.server.store.stats().get("healthy", False):
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"status": "unavailable"})
            return
        self._send_json(
            HTTPStatus.OK,
            {
                "status": "ok",
                "version": __version__,
                "index_version": self.server.resolver.index.version,
                "vlm_enabled": self.server.vlm_client is not None,
            },
        )

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path == "/v1/identify":
            self._handle_v1_identify()
            return
        if path == "/v2/resolve":
            self._handle_v2_resolve()
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

    def _handle_v1_identify(self) -> None:
        t0 = time.monotonic()
        deadline = t0 + self.server.request_timeout_sec

        if self.server.shutting_down.is_set():
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "service_unavailable"})
            return
        if not self.server.inflight_sem.acquire(blocking=False):
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "service_unavailable"})
            return

        sem_acquired = False
        self.server._enter_request()
        try:
            length, err_status = self._parse_strict_content_length(MAX_HUD_JPEG_BYTES)
            if err_status is not None or length is None:
                self._send_json(err_status or HTTPStatus.BAD_REQUEST, {"error": "invalid_request"})
                return
            if length == 0:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "invalid_request"})
                return

            rows_values = self.headers.get_all("X-Hud-Rows")
            if not rows_values or len(rows_values) != 1 or not _DIGITS_RE.match(rows_values[0].strip()):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_request"})
                return
            rows = int(rows_values[0].strip())

            read_budget = min(self.server.body_read_timeout_sec, max(0.0, deadline - time.monotonic()))
            try:
                raw_body = self._read_body_with_deadline(length, read_budget)
            except (_BodyReadTimeoutError, _IncompleteBodyError, OSError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_request"})
                return

            slot_state = self._acquire_work_slot(deadline)
            if slot_state == "shutdown":
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "service_unavailable"})
                return
            if slot_state == "timeout":
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "timeout"})
                return
            sem_acquired = True

            try:
                result = icons.identify(self.server.resolver.index, raw_body, rows)
            except (ValueError, OSError, TypeError, Image.DecompressionBombError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_request"})
                return

            body_bytes = json.dumps(result).encode("utf-8")
            self._send_json_bytes(HTTPStatus.OK, body_bytes, deadline=deadline)
        except Exception as exc:
            logger.error("center_v1_error type=%s", type(exc).__name__)
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal_error"})
        finally:
            if sem_acquired:
                self.server.concurrency_sem.release()
            self.server._exit_request()
            self.server.inflight_sem.release()

    def _handle_v2_resolve(self) -> None:
        t0 = time.monotonic()
        deadline = t0 + self.server.request_timeout_sec

        if self.server.shutting_down.is_set():
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "service_unavailable"})
            return
        if not self.server.inflight_sem.acquire(blocking=False):
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "service_unavailable"})
            return

        sem_acquired = False
        self.server._enter_request()
        try:
            length, err_status = self._parse_strict_content_length(MAX_REQUEST_BYTES)
            if err_status is not None or length is None:
                code = "payload_too_large" if err_status == int(HTTPStatus.REQUEST_ENTITY_TOO_LARGE) else "invalid_request"
                self._send_json(err_status or HTTPStatus.BAD_REQUEST, {"error": code})
                return

            read_budget = min(self.server.body_read_timeout_sec, max(0.0, deadline - time.monotonic()))
            try:
                raw_body = self._read_body_with_deadline(length, read_budget)
            except (_BodyReadTimeoutError, _IncompleteBodyError, OSError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_request"})
                return

            try:
                material = parse_request(raw_body)
            except RequestError as exc:
                if exc.status == 200:
                    self._send_json(HTTPStatus.OK, _failed_v2(exc.reason), deadline=deadline)
                else:
                    self._send_json(exc.status, {"error": exc.reason}, deadline=deadline)
                return

            slot_state = self._acquire_work_slot(deadline)
            if slot_state == "shutdown":
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "service_unavailable"})
                return
            if slot_state == "timeout":
                self._send_json(HTTPStatus.OK, _failed_v2("vlm_timeout"), deadline=deadline)
                return
            sem_acquired = True
            queue_ms = int(round((time.monotonic() - t0) * 1000))

            remaining_budget = deadline - time.monotonic()
            if remaining_budget <= 0.0:
                self._send_json(HTTPStatus.OK, _failed_v2("vlm_timeout"), deadline=deadline)
                return

            vlm_client = self.server.vlm_client
            model_name = vlm_client.config.model if vlm_client is not None else None
            prompt_ver = CENTER_PROMPT_VERSION if vlm_client is not None else None
            persist_margin = min(DEFAULT_PERSIST_MARGIN_SEC, remaining_budget * 0.2)

            resp = self.server.store.resolve(
                material,
                self.server.resolver,
                vlm=vlm_client,
                timeout_sec=remaining_budget,
                persist_margin_sec=persist_margin,
                model_name=model_name,
                prompt_version=prompt_ver,
            )

            total_ms = int(round((time.monotonic() - t0) * 1000))
            logger.info(
                "center_resolve %s",
                json.dumps(
                    {
                        "api": "v2",
                        "part_key": part_key(material.part_id)[:12],
                        "status": resp.get("status"),
                        "reason": resp.get("reason"),
                        "timeline_count": len(resp.get("timeline") or []),
                        "queue_ms": max(0, queue_ms),
                        "total_ms": max(0, total_ms),
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
            )
            self._send_json(HTTPStatus.OK, resp, deadline=deadline)
        except Exception as exc:
            logger.error("center_v2_error type=%s", type(exc).__name__)
            self._send_json(HTTPStatus.OK, _failed_v2("internal_error"), deadline=deadline)
        finally:
            if sem_acquired:
                self.server.concurrency_sem.release()
            self.server._exit_request()
            self.server.inflight_sem.release()


def run_center_server(config: CenterConfig, *, drain_timeout_sec: float = 10.0) -> int:
    """Run the VodMark v2 Center HTTP server with graceful SIGTERM/SIGINT drain and store close."""
    server = CenterHTTPServer(config)
    shutdown_started = threading.Event()

    def _handle_signal(signum: int, _frame: Any) -> None:
        if shutdown_started.is_set():
            return
        shutdown_started.set()
        server.begin_shutdown()

        def _do_shutdown() -> None:
            logger.info("Received signal %s, draining vodmark center...", signum)
            server.shutdown()

        threading.Thread(target=_do_shutdown, daemon=True).start()

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

    logger.info(
        "vodmark center listening on http://%s:%d (index=%s, max_concurrency=%d, vlm_enabled=%s)",
        config.host,
        server.server_address[1],
        server.resolver.index.version,
        config.max_concurrency,
        server.vlm_client is not None,
    )
    try:
        server.serve_forever()
    finally:
        server.begin_shutdown()
        server.wait_for_active_requests(timeout=drain_timeout_sec)
        server.server_close()
        server.close_resources()
    return 0
