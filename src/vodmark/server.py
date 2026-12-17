from __future__ import annotations

import base64
import json
import logging
import math
import select
import signal
import socket
import tempfile
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from vodmark import __version__
from vodmark.contract import (
    build_v2_extraction_response,
    encode_v2_json,
    make_v2_extraction_response,
)
from vodmark.ffmpeg import (
    DurationProbeError,
    PathNotAllowedError,
    VideoNotFoundError,
    open_pinned_media,
    resolve_allowed_root,
    terminate_active_subprocesses,
    terminate_subprocesses_for_cancel,
)
from vodmark.lol_policy import get_profile_policy
from vodmark.models import (
    AnalysisResult,
    ExtractionCancelledError,
    ExtractionTimeoutError,
    PipelineConfig,
    validate_game,
)
from vodmark.ocr import ClockOCR, RapidClockOCR
from vodmark.sources.local import extract_local_video

logger = logging.getLogger(__name__)
diagnostics_logger = logging.getLogger("vodmark.extraction")

_MAX_REQUEST_BODY_BYTES = 64 * 1024
_MAX_VIDEO_PATH_CHARS = 4096
_MAX_PROFILE_CHARS = 64
_MAX_JSON_DEPTH = 16
_HARD_CANCEL_GRACE_SEC = 2.0
_TOO_MANY_CONNECTIONS_BODY = b'{"error":"Too many connections"}'
_TOO_MANY_CONNECTIONS_RESPONSE = (
    b"HTTP/1.1 503 Service Unavailable\r\n"
    b"Content-Type: application/json; charset=utf-8\r\n"
    + f"Content-Length: {len(_TOO_MANY_CONNECTIONS_BODY)}\r\n".encode("ascii")
    + b"Connection: close\r\n\r\n"
    + _TOO_MANY_CONNECTIONS_BODY
)


class _BodyReadTimeoutError(TimeoutError):
    """Raised when reading an HTTP request body exceeds the absolute deadline."""


class _IncompleteBodyError(ValueError):
    """Raised when the client closes the connection before sending Content-Length bytes."""


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError("Duplicate JSON key.")
        obj[k] = v
    return obj


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError("Non-finite JSON constant not allowed.")


def _check_json_depth(obj: Any, depth: int = 0) -> None:
    if depth > _MAX_JSON_DEPTH:
        raise ValueError("JSON nesting depth exceeded.")
    if isinstance(obj, dict):
        for v in obj.values():
            _check_json_depth(v, depth + 1)
    elif isinstance(obj, list):
        for v in obj:
            _check_json_depth(v, depth + 1)


def _parse_strict_json(raw_body: bytes) -> Any:
    text = raw_body.decode("utf-8")
    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_finite_constant,
        )
    except RecursionError:
        raise ValueError("JSON nesting depth exceeded.") from None
    _check_json_depth(parsed)
    return parsed


def _parse_extract_request(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")

    video_path = payload.get("video_path")
    if not isinstance(video_path, str) or not video_path.strip():
        raise ValueError("'video_path' must be a non-empty string.")

    game = payload.get("game", "lol")
    validate_game(game)

    min_duration_sec = payload.get("min_duration_sec", 600)
    if not _is_int(min_duration_sec) or min_duration_sec < 0:
        raise ValueError("'min_duration_sec' must be an integer >= 0.")

    coarse_step_sec = payload.get("coarse_step_sec", 120)
    if not _is_int(coarse_step_sec) or coarse_step_sec <= 0:
        raise ValueError("'coarse_step_sec' must be an integer > 0.")

    timeout_sec = payload.get("timeout_sec", 45)
    if (
        not _is_number(timeout_sec)
        or not math.isfinite(float(timeout_sec))
        or float(timeout_sec) <= 0
    ):
        raise ValueError("'timeout_sec' must be a finite number > 0.")

    max_hud_bytes = payload.get("max_hud_bytes", 100_000)
    if not _is_int(max_hud_bytes) or max_hud_bytes <= 0:
        raise ValueError("'max_hud_bytes' must be an integer > 0.")

    return {
        "video_path": video_path,
        "game": game,
        "min_duration_sec": int(min_duration_sec),
        "coarse_step_sec": int(coarse_step_sec),
        "timeout_sec": float(timeout_sec),
        "max_hud_bytes": int(max_hud_bytes),
    }


def _parse_v2_extract_request(payload: Any) -> tuple[str, str]:
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")

    extra = set(payload.keys()) - {"video_path", "profile"}
    if extra:
        raise ValueError("Request body only accepts 'video_path' and 'profile'.")

    video_path = payload.get("video_path")
    if (
        not isinstance(video_path, str)
        or not video_path.strip()
        or len(video_path) > _MAX_VIDEO_PATH_CHARS
        or "\x00" in video_path
    ):
        raise ValueError("'video_path' must be a valid non-empty string.")

    profile = payload.get("profile")
    if (
        not isinstance(profile, str)
        or not profile.strip()
        or len(profile.strip()) > _MAX_PROFILE_CHARS
        or "\x00" in profile
    ):
        raise ValueError("'profile' must be a valid non-empty string.")

    return video_path, profile.strip()


class VodmarkHTTPServer(ThreadingHTTPServer):
    """Threaded stdlib HTTP server hosting the vodmark Sidecar API (/v1 and /v2)."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        workers: int = 2,
        max_concurrency: int = 2,
        allowed_dir: str | Path | None = None,
        ocr_backend: ClockOCR | None = None,
        extract_fn: Callable[..., AnalysisResult] | None = None,
        max_inflight: int | None = None,
        max_connections: int | None = None,
        body_read_timeout_sec: float = 5.0,
        header_read_timeout_sec: float = 5.0,
    ) -> None:
        if workers <= 0:
            raise ValueError(f"workers must be >= 1, got {workers}")
        if max_concurrency <= 0:
            raise ValueError(f"max_concurrency must be >= 1, got {max_concurrency}")
        eff_inflight = max_inflight if max_inflight is not None else max(8, max_concurrency * 4)
        if eff_inflight <= 0:
            raise ValueError(f"max_inflight must be >= 1, got {eff_inflight}")
        eff_conns = max_connections if max_connections is not None else max(32, eff_inflight * 2)
        if eff_conns <= 0:
            raise ValueError(f"max_connections must be >= 1, got {eff_conns}")
        if not math.isfinite(body_read_timeout_sec) or body_read_timeout_sec <= 0:
            raise ValueError(f"body_read_timeout_sec must be > 0, got {body_read_timeout_sec}")
        if not math.isfinite(header_read_timeout_sec) or header_read_timeout_sec <= 0:
            raise ValueError(f"header_read_timeout_sec must be > 0, got {header_read_timeout_sec}")

        self.workers = workers
        self.max_concurrency = max_concurrency
        self.max_inflight = eff_inflight
        self.max_connections = eff_conns
        self.body_read_timeout_sec = float(body_read_timeout_sec)
        self.header_read_timeout_sec = float(header_read_timeout_sec)
        self.allowed_dir: Path | None = None
        self._allowed_dir_identity: tuple[int, int] | None = None
        if allowed_dir is not None:
            try:
                resolved_root, root_id = resolve_allowed_root(allowed_dir)
                self.allowed_dir = resolved_root
                self._allowed_dir_identity = root_id
            except PathNotAllowedError:
                # Preserve v1 startup even when allowed_dir is unavailable; v2 fails closed.
                try:
                    self.allowed_dir = Path(allowed_dir).expanduser().resolve()
                except (OSError, ValueError, RuntimeError):
                    self.allowed_dir = Path(allowed_dir)
                self._allowed_dir_identity = None
        self.ocr_backend: ClockOCR = ocr_backend if ocr_backend is not None else RapidClockOCR()
        self.extract_fn: Callable[..., AnalysisResult] = extract_fn or extract_local_video
        self.concurrency_sem = threading.Semaphore(max_concurrency)
        self.inflight_sem = threading.Semaphore(eff_inflight)
        self._conn_sem = threading.Semaphore(eff_conns)
        self.shutting_down = threading.Event()
        self._active_requests = 0
        self._active_cancel_events: set[threading.Event] = set()
        self._active_cond = threading.Condition()
        super().__init__(server_address, VodmarkRequestHandler)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._conn_sem.acquire(blocking=False):
            try:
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

    def _enter_request(self, cancel_event: threading.Event | None = None) -> None:
        with self._active_cond:
            self._active_requests += 1
            if cancel_event is not None:
                if self.shutting_down.is_set():
                    cancel_event.set()
                self._active_cancel_events.add(cancel_event)

    def _exit_request(self, cancel_event: threading.Event | None = None) -> None:
        with self._active_cond:
            if cancel_event is not None:
                self._active_cancel_events.discard(cancel_event)
            self._active_requests = max(0, self._active_requests - 1)
            if self._active_requests == 0:
                self._active_cond.notify_all()

    def wait_for_active_requests(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + max(0.0, timeout)
        with self._active_cond:
            while self._active_requests > 0:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                self._active_cond.wait(timeout=rem)
            return True

    def begin_shutdown(self) -> None:
        with self._active_cond:
            self.shutting_down.set()
            for ev in list(self._active_cancel_events):
                ev.set()
        terminate_active_subprocesses()


class VodmarkRequestHandler(BaseHTTPRequestHandler):
    server: VodmarkHTTPServer  # type: ignore[assignment]

    def setup(self) -> None:
        super().setup()
        try:
            self.connection.settimeout(self.server.header_read_timeout_sec)
        except OSError:
            pass

    def log_message(self, format: str, *args: Any) -> None:
        logger.info("%s - %s", self.address_string(), format % args)

    def _send_json_bytes(self, status: int, raw: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self._send_json_bytes(status, raw)

    def _read_body_with_deadline(self, content_length: int, timeout_sec: float) -> bytes:
        deadline = time.monotonic() + timeout_sec
        chunks: list[bytes] = []
        remaining = content_length
        try:
            while remaining > 0:
                left = deadline - time.monotonic()
                if left <= 0:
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

    def _start_request_watcher(
        self,
        req_cancel: threading.Event,
        hard_deadline: float,
        disconnected: threading.Event,
    ) -> tuple[threading.Event, threading.Thread]:
        stop_event = threading.Event()
        sock = self.connection
        dontwait = getattr(socket, "MSG_DONTWAIT", 0)

        def _watch() -> None:
            while not stop_event.is_set():
                if self.server.shutting_down.is_set():
                    req_cancel.set()
                    return
                if time.monotonic() >= hard_deadline:
                    req_cancel.set()
                    terminate_subprocesses_for_cancel(req_cancel)
                    return
                try:
                    readable, _, _ = select.select([sock], [], [], 0.05)
                except (OSError, ValueError):
                    disconnected.set()
                    req_cancel.set()
                    terminate_subprocesses_for_cancel(req_cancel)
                    return
                if readable and not stop_event.is_set():
                    try:
                        chunk = sock.recv(4096, dontwait)
                    except BlockingIOError:
                        stop_event.wait(0.05)
                        continue
                    except (ConnectionResetError, BrokenPipeError, OSError):
                        chunk = b""
                    if chunk == b"":
                        disconnected.set()
                        req_cancel.set()
                        terminate_subprocesses_for_cancel(req_cancel)
                        return
                    # HTTP/1.0 does not pipeline; drain unexpected bytes and rate-limit polling.
                    stop_event.wait(0.05)

        t = threading.Thread(target=_watch, daemon=True)
        t.start()
        return stop_event, t

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/health":
            self._send_json(
                HTTPStatus.OK,
                {"status": "ok", "version": __version__},
            )
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path == "/v1/extract":
            self._handle_v1_extract()
            return
        if path == "/v2/extract":
            self._handle_v2_extract()
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})

    def _handle_v1_extract(self) -> None:
        try:
            self.connection.settimeout(None)
        except OSError:
            pass

        if self.server.shutting_down.is_set():
            self._send_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {"error": "Server is shutting down."},
            )
            return

        content_length_raw = self.headers.get("Content-Length")
        if content_length_raw is None:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing Content-Length header."})
            return
        try:
            content_length = int(content_length_raw)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header."})
            return
        if content_length < 0 or content_length > _MAX_REQUEST_BODY_BYTES:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": f"Request body size out of bounds (max {_MAX_REQUEST_BODY_BYTES} bytes)."},
            )
            return

        raw_body = self.rfile.read(content_length)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON body: {exc}"})
            return

        try:
            req = _parse_extract_request(payload)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        try:
            video_path = Path(req["video_path"]).expanduser().resolve()
        except (ValueError, OSError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid video_path: {exc}"})
            return

        if (
            self.server.allowed_dir is not None
            and not video_path.is_relative_to(self.server.allowed_dir)
        ):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": f"video_path is outside allowed_dir: {req['video_path']}"},
            )
            return

        if not video_path.is_file():
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": f"Video file not found: {req['video_path']}"},
            )
            return

        t0 = time.monotonic()
        timeout_sec: float = req["timeout_sec"]
        acquired = self.server.concurrency_sem.acquire(timeout=timeout_sec)
        if not acquired:
            diagnostics_logger.warning("extract_timeout stage=queue timeout_sec=%s", timeout_sec)
            self._send_json(
                HTTPStatus.GATEWAY_TIMEOUT,
                {"error": f"Timed out waiting for extraction slot after {timeout_sec}s."},
            )
            return

        try:
            if self.server.shutting_down.is_set():
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {"error": "Server is shutting down."},
                )
                return

            remaining_timeout = timeout_sec - (time.monotonic() - t0)
            if remaining_timeout <= 0:
                diagnostics_logger.warning("extract_timeout stage=queue timeout_sec=%s", timeout_sec)
                self._send_json(
                    HTTPStatus.GATEWAY_TIMEOUT,
                    {"error": f"Extraction timed out after {timeout_sec}s."},
                )
                return

            self.server._enter_request()
            try:
                with tempfile.TemporaryDirectory(prefix="vodmark_sidecar_") as tmp_dir:
                    hud_tmp = Path(tmp_dir) / "hud.jpg"
                    cfg = PipelineConfig(
                        game=req["game"],
                        min_duration_sec=req["min_duration_sec"],
                        coarse_step_sec=req["coarse_step_sec"],
                        max_workers=self.server.workers,
                        total_timeout_sec=remaining_timeout,
                        max_hud_bytes=req["max_hud_bytes"],
                        enable_vlm=False,
                    )
                    extract_kwargs: dict[str, Any] = {
                        "config": cfg,
                        "hud_out": hud_tmp,
                        "ocr_backend": self.server.ocr_backend,
                    }
                    if self.server.extract_fn is extract_local_video:
                        extract_kwargs["cancel_event"] = self.server.shutting_down
                    result = self.server.extract_fn(video_path, **extract_kwargs)

                    hud_jpeg_base64: str | None = None
                    if not result.skipped and result.hud_image_path:
                        hud_file = Path(result.hud_image_path)
                        if hud_file.is_file():
                            hud_jpeg_base64 = base64.b64encode(hud_file.read_bytes()).decode("ascii")

                elapsed = time.monotonic() - t0
                diagnostics = result.diagnostics()
                diagnostics_logger.info("extract_summary %s", json.dumps({
                    **diagnostics,
                    "duration_sec": result.duration_sec,
                    "requested_step_sec": cfg.coarse_step_sec,
                    "timeout_sec": timeout_sec,
                    "queue_sec": round(timeout_sec - remaining_timeout, 3),
                    "request_sec": round(elapsed, 3),
                    "status": 504 if elapsed >= timeout_sec else 200,
                    "skipped": result.skipped,
                    "segments": len(result.segments),
                    "hud_strips": result.hud_strips_count,
                }))
                if elapsed >= timeout_sec:
                    self._send_json(
                        HTTPStatus.GATEWAY_TIMEOUT,
                        {"error": f"Extraction timed out after {timeout_sec}s."},
                    )
                    return

                response = {
                    "schema_version": result.schema_version,
                    "game": result.game,
                    "duration_sec": result.duration_sec,
                    **diagnostics,
                    "skipped": result.skipped,
                    "skip_reason": result.skip_reason,
                    "segments": [
                        {
                            "index": seg.index,
                            "start_sec": seg.start_sec,
                            "end_sec": seg.end_sec,
                            "confidence": seg.confidence,
                            "detection_method": seg.detection_method,
                            "continues_from_prev_part": seg.continues_from_prev_part,
                            "continues_to_next_part": seg.continues_to_next_part,
                            "sample_count": seg.sample_count,
                        }
                        for seg in result.segments
                    ],
                    "hud_strip_segment_indices": list(result.hud_strip_segment_indices),
                    "hud_jpeg_base64": hud_jpeg_base64,
                }
                self._send_json(HTTPStatus.OK, response)
            finally:
                self.server._exit_request()
        except ExtractionCancelledError:
            try:
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {"error": "Server is shutting down."},
                )
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
        except ExtractionTimeoutError as exc:
            diagnostics_logger.warning("extract_timeout elapsed_sec=%.3f error=%s", time.monotonic() - t0, exc)
            self._send_json(HTTPStatus.GATEWAY_TIMEOUT, {"error": str(exc)})
        except FileNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            logger.exception("Unhandled error during /v1/extract for %s", video_path)
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
        finally:
            self.server.concurrency_sem.release()

    def _handle_v2_extract(self) -> None:
        t0 = time.monotonic()

        if self.server.shutting_down.is_set():
            self._send_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {"error": "Server is shutting down."},
            )
            return

        if not self.server.inflight_sem.acquire(blocking=False):
            self._send_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {"error": "Too many in-flight extraction requests."},
            )
            return

        try:
            content_length_raw = self.headers.get("Content-Length")
            if content_length_raw is None:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing Content-Length header."})
                return
            try:
                content_length = int(content_length_raw)
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header."})
                return
            if content_length < 0:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header."})
                return
            if content_length > _MAX_REQUEST_BODY_BYTES:
                self.close_connection = True
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"error": f"Request body exceeds {_MAX_REQUEST_BODY_BYTES} bytes."},
                )
                return

            try:
                raw_body = self._read_body_with_deadline(
                    content_length, self.server.body_read_timeout_sec
                )
            except (_BodyReadTimeoutError, _IncompleteBodyError) as exc:
                self.close_connection = True
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            try:
                parsed = _parse_strict_json(raw_body)
                raw_video_path, profile = _parse_v2_extract_request(parsed)
            except UnicodeDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Request body must be valid UTF-8."})
                return
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body."})
                return
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            policy = get_profile_policy(profile)
            if policy is None:
                self._send_json_bytes(
                    HTTPStatus.OK,
                    encode_v2_json(
                        make_v2_extraction_response(
                            "failed", reason="unsupported_profile", timeline=[]
                        )
                    ),
                )
                return

            if self.server.allowed_dir is None or self.server._allowed_dir_identity is None:
                self._send_json_bytes(
                    HTTPStatus.OK,
                    encode_v2_json(
                        make_v2_extraction_response(
                            "failed", reason="path_not_allowed", timeline=[]
                        )
                    ),
                )
                return

            try:
                pinned = open_pinned_media(
                    raw_video_path,
                    self.server.allowed_dir,
                    expected_root_id=self.server._allowed_dir_identity,
                )
            except PathNotAllowedError:
                self._send_json_bytes(
                    HTTPStatus.OK,
                    encode_v2_json(
                        make_v2_extraction_response(
                            "failed", reason="path_not_allowed", timeline=[]
                        )
                    ),
                )
                return
            except VideoNotFoundError:
                self._send_json_bytes(
                    HTTPStatus.OK,
                    encode_v2_json(
                        make_v2_extraction_response(
                            "failed", reason="video_not_found", timeline=[]
                        )
                    ),
                )
                return

            req_cancel = threading.Event()
            disconnected = threading.Event()
            budget_deadline = t0 + policy.total_timeout_sec
            hard_deadline = budget_deadline + _HARD_CANCEL_GRACE_SEC
            watcher_stop: threading.Event | None = None
            watcher_thread: threading.Thread | None = None
            sem_acquired = False

            self.server._enter_request(req_cancel)
            try:
                watcher_stop, watcher_thread = self._start_request_watcher(
                    req_cancel, hard_deadline, disconnected
                )

                # Wait for concurrency slot while counting queue wait against the 40s total budget.
                while not sem_acquired:
                    if self.server.shutting_down.is_set():
                        self._stop_watcher(watcher_stop, watcher_thread)
                        self._send_json(
                            HTTPStatus.SERVICE_UNAVAILABLE,
                            {"error": "Server is shutting down."},
                        )
                        return
                    if disconnected.is_set():
                        return
                    remaining = budget_deadline - time.monotonic()
                    if remaining < policy.min_remaining_budget_sec:
                        self._stop_watcher(watcher_stop, watcher_thread)
                        self._send_v2_json(
                            make_v2_extraction_response(
                                "failed", reason="extract_budget_exhausted", timeline=[]
                            ),
                            profile=policy.profile,
                            queue_sec=time.monotonic() - t0,
                            request_sec=time.monotonic() - t0,
                        )
                        return
                    wait_slice = min(0.05, max(0.005, remaining - policy.min_remaining_budget_sec))
                    sem_acquired = self.server.concurrency_sem.acquire(timeout=wait_slice)

                queue_sec = time.monotonic() - t0
                if self.server.shutting_down.is_set():
                    self._stop_watcher(watcher_stop, watcher_thread)
                    self._send_json(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"error": "Server is shutting down."},
                    )
                    return
                if disconnected.is_set():
                    return

                remaining_budget = budget_deadline - time.monotonic()
                if remaining_budget < policy.min_remaining_budget_sec:
                    self._stop_watcher(watcher_stop, watcher_thread)
                    self._send_v2_json(
                        make_v2_extraction_response(
                            "failed", reason="extract_budget_exhausted", timeline=[]
                        ),
                        profile=policy.profile,
                        queue_sec=queue_sec,
                        request_sec=time.monotonic() - t0,
                    )
                    return

                cfg = policy.to_pipeline_config(
                    workers=self.server.workers,
                    total_timeout_sec=remaining_budget,
                )

                hud_bytes: bytes | None = None
                with tempfile.TemporaryDirectory(prefix="vodmark_v2_") as tmp_dir:
                    hud_tmp = Path(tmp_dir) / "hud.jpg"
                    extract_kwargs: dict[str, Any] = {
                        "config": cfg,
                        "hud_out": hud_tmp,
                        "ocr_backend": self.server.ocr_backend,
                        "cancel_event": req_cancel,
                    }
                    result = self.server.extract_fn(pinned, **extract_kwargs)
                    if not result.skipped and result.hud_image_path:
                        hud_file = Path(result.hud_image_path)
                        if hud_file.is_file():
                            hud_bytes = hud_file.read_bytes()

                response = build_v2_extraction_response(
                    result,
                    policy=policy,
                    hud_jpeg_bytes=hud_bytes,
                )
                self._stop_watcher(watcher_stop, watcher_thread)
                if not disconnected.is_set():
                    self._send_v2_json(
                        response,
                        profile=policy.profile,
                        queue_sec=queue_sec,
                        request_sec=time.monotonic() - t0,
                        result=result,
                    )
            except DurationProbeError:
                self._stop_watcher(watcher_stop, watcher_thread)
                if not disconnected.is_set():
                    self._send_v2_json(
                        make_v2_extraction_response(
                            "failed", reason="duration_probe_failed", timeline=[]
                        ),
                        profile=policy.profile,
                        queue_sec=0.0,
                        request_sec=time.monotonic() - t0,
                    )
            except ExtractionTimeoutError as exc:
                self._stop_watcher(watcher_stop, watcher_thread)
                reason = (
                    "coarse_circuit_breaker"
                    if "coarse_circuit_breaker" in str(exc)
                    else "extract_budget_exhausted"
                )
                if not disconnected.is_set():
                    self._send_v2_json(
                        make_v2_extraction_response("failed", reason=reason, timeline=[]),
                        profile=policy.profile,
                        queue_sec=0.0,
                        request_sec=time.monotonic() - t0,
                    )
            except ExtractionCancelledError:
                self._stop_watcher(watcher_stop, watcher_thread)
                if self.server.shutting_down.is_set():
                    try:
                        self._send_json(
                            HTTPStatus.SERVICE_UNAVAILABLE,
                            {"error": "Server is shutting down."},
                        )
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                elif not disconnected.is_set():
                    self._send_v2_json(
                        make_v2_extraction_response(
                            "failed", reason="extract_budget_exhausted", timeline=[]
                        ),
                        profile=policy.profile,
                        queue_sec=0.0,
                        request_sec=time.monotonic() - t0,
                    )
            except Exception as exc:
                self._stop_watcher(watcher_stop, watcher_thread)
                logger.error("Unhandled internal error during /v2/extract: %s", type(exc).__name__)
                if not disconnected.is_set():
                    self._send_v2_json(
                        make_v2_extraction_response(
                            "failed", reason="internal_error", timeline=[]
                        ),
                        profile=policy.profile,
                        queue_sec=0.0,
                        request_sec=time.monotonic() - t0,
                    )
            finally:
                self._stop_watcher(watcher_stop, watcher_thread)
                req_cancel.set()
                terminate_subprocesses_for_cancel(req_cancel)
                pinned.close()
                if sem_acquired:
                    self.server.concurrency_sem.release()
                self.server._exit_request(req_cancel)
        finally:
            self.server.inflight_sem.release()

    @staticmethod
    def _stop_watcher(
        stop_event: threading.Event | None,
        watcher_thread: threading.Thread | None,
    ) -> None:
        if stop_event is not None:
            stop_event.set()
        if watcher_thread is not None and watcher_thread.is_alive():
            watcher_thread.join(timeout=1.0)

    def _send_v2_json(
        self,
        body: dict[str, Any],
        *,
        profile: str,
        queue_sec: float,
        request_sec: float,
        result: AnalysisResult | None = None,
    ) -> None:
        summary: dict[str, Any] = {
            "api": "v2",
            "profile": profile,
            "status": body.get("status"),
            "reason": body.get("reason"),
            "timeline_count": len(body.get("timeline") or []),
            "queue_sec": round(max(0.0, queue_sec), 3),
            "request_sec": round(max(0.0, request_sec), 3),
        }
        if result is not None:
            summary.update(
                {
                    "duration_sec": result.duration_sec,
                    "partial": result.partial,
                    "adaptive": result.adaptive,
                    "partial_reasons": list(result.partial_reasons),
                    "sparse_flv": result.sparse_flv,
                    "sparse_fallback_reason": result.sparse_fallback_reason,
                    "planned_samples": result.planned_samples,
                    "attempted_samples": result.attempted_samples,
                    "successful_samples": result.successful_samples,
                }
            )
        diagnostics_logger.info("extract_v2_summary %s", json.dumps(summary, ensure_ascii=False))
        try:
            self._send_json_bytes(HTTPStatus.OK, encode_v2_json(body))
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


def run_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8090,
    workers: int = 2,
    max_concurrency: int = 2,
    allowed_dir: str | Path | None = None,
) -> int:
    """Start the vodmark Sidecar HTTP server and handle SIGTERM/SIGINT gracefully."""
    server = VodmarkHTTPServer(
        (host, port),
        workers=workers,
        max_concurrency=max_concurrency,
        allowed_dir=allowed_dir,
    )

    shutdown_started = threading.Event()

    def _handle_signal(signum: int, _frame: Any) -> None:
        if shutdown_started.is_set():
            return
        shutdown_started.set()
        server.shutting_down.set()

        def _do_shutdown() -> None:
            logger.info("Received signal %s, shutting down vodmark sidecar...", signum)
            server.begin_shutdown()
            server.shutdown()

        threading.Thread(target=_do_shutdown, daemon=True).start()

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

    logger.info(
        "vodmark sidecar listening on http://%s:%d (workers=%d, max_concurrency=%d)",
        host,
        port,
        workers,
        max_concurrency,
    )
    try:
        server.serve_forever()
    finally:
        server.wait_for_active_requests(timeout=5.0)
        terminate_active_subprocesses()
        server.server_close()
    return 0
