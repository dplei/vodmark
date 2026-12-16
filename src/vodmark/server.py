from __future__ import annotations

import base64
import json
import logging
import math
import signal
import tempfile
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from vodmark import __version__
from vodmark.ffmpeg import terminate_active_subprocesses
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


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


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


class VodmarkHTTPServer(ThreadingHTTPServer):
    """Threaded stdlib HTTP server hosting the vodmark Sidecar API."""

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
    ) -> None:
        if workers <= 0:
            raise ValueError(f"workers must be >= 1, got {workers}")
        if max_concurrency <= 0:
            raise ValueError(f"max_concurrency must be >= 1, got {max_concurrency}")

        self.workers = workers
        self.max_concurrency = max_concurrency
        self.allowed_dir: Path | None = (
            Path(allowed_dir).expanduser().resolve() if allowed_dir is not None else None
        )
        self.ocr_backend: ClockOCR = ocr_backend if ocr_backend is not None else RapidClockOCR()
        self.extract_fn: Callable[..., AnalysisResult] = extract_fn or extract_local_video
        self.concurrency_sem = threading.Semaphore(max_concurrency)
        self.shutting_down = threading.Event()
        self._active_requests = 0
        self._active_cond = threading.Condition()
        super().__init__(server_address, VodmarkRequestHandler)

    def _enter_request(self) -> None:
        with self._active_cond:
            self._active_requests += 1

    def _exit_request(self) -> None:
        with self._active_cond:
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
        self.shutting_down.set()
        terminate_active_subprocesses()


class VodmarkRequestHandler(BaseHTTPRequestHandler):
    server: VodmarkHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        logger.info("%s - %s", self.address_string(), format % args)

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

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
        if path != "/v1/extract":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})
            return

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
