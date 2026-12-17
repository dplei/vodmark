"""Center-only OpenAI-compatible single-shot VLM client (Stage 2C).

Strict security guardrails:
- Trusted absolute http/https base_url only (no userinfo, query, fragment, or control chars).
- Direct http.client transport: no proxies, no redirects, no retries, full TLS verification.
- Absolute monotonic deadline across connect, send, trickling headers, and trickling body.
- <= 256 KiB upstream body limit, identity Content-Encoding only, strict JSON parsing.
- Privacy-preserving: sends only versioned prompt + missed row count + clean JPEG pixels.
- Fixed safe error codes; never leaks API keys, headers, URLs, or upstream error bodies.
"""

from __future__ import annotations

import base64
import http.client
import json
import math
import re
import socket
import ssl
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import urlsplit

from vodmark.contract import MAX_HUD_ROWS, parse_strict_json
from vodmark.resolve import MAX_MODEL_BYTES
from vodmark.store import VlmOutcome, VlmRequest

CENTER_PROMPT_VERSION = "lol-v2-1"
CENTER_VLM_API_KEY_ENV = "VODMARK_CENTER_VLM_API_KEY"
MAX_UPSTREAM_BYTES = MAX_MODEL_BYTES  # 256 KiB
_MAX_TOKEN_COUNT = 1_000_000_000
_READ_CHUNK_BYTES = 8192

_ALLOWED_REASONING_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh"})
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9_.:/-]{1,64}\Z")


def validate_vlm_base_url(raw: str) -> str:
    """Validate and normalize a trusted OpenAI-compatible base URL.

    Raises ValueError with a fixed safe message (never echoing the input URL).
    """
    err = "vlm.base_url must be a valid absolute http/https URL without userinfo, query, or fragment"
    if not isinstance(raw, str):
        raise ValueError(err)
    s = raw.strip()
    if not s or len(s) > 2048:
        raise ValueError(err)
    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in s):
        raise ValueError(err)
    if "?" in s or "#" in s:
        raise ValueError(err)

    parsed = urlsplit(s)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(err)
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError(err)
    if parsed.query or parsed.fragment:
        raise ValueError(err)
    host = parsed.hostname
    if not host:
        raise ValueError(err)
    try:
        port = parsed.port
    except ValueError:
        raise ValueError(err) from None
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(err)

    # Reconstruct normalized URL with trailing slash stripped.
    host_part = f"[{host}]" if ":" in host else host
    netloc = f"{host_part}:{port}" if port is not None else host_part
    path = parsed.path.rstrip("/")
    return f"{scheme}://{netloc}{path}"


def validate_model_id(raw: str) -> str:
    """Validate a safe model identifier."""
    err = "vlm.model must be a valid 1-64 char model identifier"
    if not isinstance(raw, str):
        raise ValueError(err)
    s = raw.strip()
    if not s or "://" in s or ".." in s or s.startswith("/") or not _MODEL_ID_RE.match(s):
        raise ValueError(err)
    return s


def validate_api_key(raw: str) -> str:
    """Validate a dedicated center VLM API key without echoing its value."""
    err = f"{CENTER_VLM_API_KEY_ENV} must be a non-empty single-line ASCII secret"
    if not isinstance(raw, str):
        raise ValueError(err)
    s = raw.strip()
    if not s or len(s) > 4096:
        raise ValueError(err)
    if any(ord(ch) < 0x21 or ord(ch) > 0x7E for ch in s):
        raise ValueError(err)
    return s


@dataclass(frozen=True)
class CenterVlmConfig:
    """Validated configuration for the center-only VLM client."""

    base_url: str
    api_key: str = field(repr=False)
    model: str
    reasoning_effort: str | None = None
    timeout_sec: float = 30.0
    max_tokens: int = 512

    def __post_init__(self) -> None:
        norm_url = validate_vlm_base_url(self.base_url)
        norm_key = validate_api_key(self.api_key)
        norm_model = validate_model_id(self.model)

        object.__setattr__(self, "base_url", norm_url)
        object.__setattr__(self, "api_key", norm_key)
        object.__setattr__(self, "model", norm_model)

        if self.reasoning_effort is not None:
            if (
                not isinstance(self.reasoning_effort, str)
                or self.reasoning_effort not in _ALLOWED_REASONING_EFFORTS
            ):
                raise ValueError("vlm.reasoning_effort must be one of none/minimal/low/medium/high/xhigh")

        if (
            not isinstance(self.timeout_sec, (int, float))
            or isinstance(self.timeout_sec, bool)
            or not math.isfinite(float(self.timeout_sec))
            or float(self.timeout_sec) <= 0.0
            or float(self.timeout_sec) > 50.0
        ):
            raise ValueError("vlm.timeout_sec must be a finite number in (0, 50]")
        object.__setattr__(self, "timeout_sec", float(self.timeout_sec))

        if type(self.max_tokens) is not int or not (1 <= self.max_tokens <= 4096):
            raise ValueError("vlm.max_tokens must be an integer in [1, 4096]")


def build_lol_prompt(rows: int) -> str:
    """Build versioned prompt (§8.3-8.4) using only missed row count."""
    if type(rows) is not int or not (1 <= rows <= MAX_HUD_ROWS):
        raise ValueError("invalid rows count")
    return (
        f"This image contains {rows} candidate League of Legends bottom HUD strips stacked vertically "
        f"from top (index 1) to bottom (index {rows}). "
        "For each strip, first determine whether it is genuinely a League of Legends player-POV in-game bottom HUD "
        "(showing a single champion portrait + Passive/Q/W/E/R skill icons + HP/mana bar; "
        "set is_lol to false for other games, desktop/chatting screens, or esports/spectator 10-player scoreboards). "
        "If is_lol is true, identify the champion played primarily by the Passive + Q/W/E/R skill icons "
        "(portraits may use skins). "
        "Set champion_en to the official Riot Data Dragon champion ID (e.g. Sylas, Jayce, LeeSin, KSante) "
        "and champion_zh to the canonical Simplified Chinese (zh_CN) display name for that exact ID in Data Dragon "
        "(e.g. 塞拉斯, 杰斯). Do not use nicknames, abbreviations, champion titles/epithets, or invented names; "
        "if uncertain, set champion_en and champion_zh to null. "
        "If is_lol is false, set champion_en and champion_zh to null. "
        "Return ONLY a single valid JSON object with no extra text: "
        '{"games":[{"index":1,"is_lol":true,"champion_en":"Jayce","champion_zh":"杰斯"}]}'
    )


def _extract_bounded_token(usage: dict[str, Any], key: str) -> int | None:
    val = usage.get(key)
    if type(val) is int and 0 <= val <= _MAX_TOKEN_COUNT:
        return val
    return None


def _parse_chat_completion(raw: bytes) -> tuple[str, int | None, int | None, int | None]:
    body = parse_strict_json(raw)
    if not isinstance(body, dict):
        raise ValueError("response body is not an object")
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("missing choices")
    first = choices[0]
    if not isinstance(first, dict):
        raise ValueError("invalid choice")
    message = first.get("message")
    if not isinstance(message, dict):
        raise ValueError("missing message")
    content_raw = message.get("content")
    if isinstance(content_raw, str):
        content = content_raw
    elif isinstance(content_raw, list):
        parts: list[str] = []
        for part in content_raw:
            if not isinstance(part, dict):
                raise ValueError("invalid content part")
            if part.get("type") == "text":
                txt = part.get("text")
                if not isinstance(txt, str):
                    raise ValueError("invalid text part")
                parts.append(txt)
        content = "".join(parts)
    else:
        raise ValueError("invalid content")

    if not content.strip():
        raise ValueError("empty content")

    pt = ct = tt = None
    usage = body.get("usage")
    if isinstance(usage, dict):
        pt = _extract_bounded_token(usage, "prompt_tokens")
        ct = _extract_bounded_token(usage, "completion_tokens")
        tt = _extract_bounded_token(usage, "total_tokens")
    return content, pt, ct, tt


class CenterVlmClient:
    """Single-shot, no-redirect, no-proxy, deadline-bounded OpenAI-compatible VLM client."""

    def __init__(
        self,
        config: CenterVlmConfig,
        *,
        ssl_context: ssl.SSLContext | None = None,
        mono_clock: Callable[[], float] | None = None,
    ) -> None:
        self.config = config
        self._mono = mono_clock or time.monotonic
        parsed = urlsplit(config.base_url)
        self._scheme = parsed.scheme.lower()
        assert parsed.hostname is not None
        self._host = parsed.hostname
        self._port = parsed.port or (443 if self._scheme == "https" else 80)
        base_path = parsed.path.rstrip("/")
        if base_path.endswith("/chat/completions"):
            self._endpoint_path = base_path
        else:
            self._endpoint_path = f"{base_path}/chat/completions"
        self._ssl_context = ssl_context if ssl_context is not None else ssl.create_default_context()

    def _make_error(self, error: str, http_status: int | None = None) -> VlmOutcome:
        return VlmOutcome(
            content=None,
            error=error,
            http_status=http_status,
            model=self.config.model,
            prompt_version=CENTER_PROMPT_VERSION,
        )

    def __call__(self, request: VlmRequest) -> VlmOutcome:
        if not isinstance(request.jpeg, (bytes, bytearray)) or not request.jpeg:
            return self._make_error("vlm_invalid_response")
        if type(request.rows) is not int or not (1 <= request.rows <= MAX_HUD_ROWS):
            return self._make_error("vlm_invalid_response")

        now = self._mono()
        effective_deadline = min(float(request.deadline_monotonic), now + self.config.timeout_sec)
        remaining = effective_deadline - now
        if remaining <= 0.0:
            return self._make_error("vlm_timeout")

        data_url = f"data:image/jpeg;base64,{base64.b64encode(bytes(request.jpeg)).decode('ascii')}"
        payload: dict[str, Any] = {
            "model": self.config.model,
            "temperature": 0.0,
            "max_tokens": self.config.max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": build_lol_prompt(request.rows)},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
        }
        if self.config.reasoning_effort is not None:
            payload["reasoning_effort"] = self.config.reasoning_effort

        body_bytes = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Accept-Encoding": "identity",
            "Content-Length": str(len(body_bytes)),
            "Connection": "close",
            "User-Agent": "vodmark-center/2",
        }

        conn_lock = threading.Lock()
        timed_out = threading.Event()
        if self._scheme == "https":
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                self._host,
                self._port,
                timeout=remaining,
                context=self._ssl_context,
            )
        else:
            conn = http.client.HTTPConnection(
                self._host,
                self._port,
                timeout=remaining,
            )

        # http.client detaches conn.sock when a response says Connection: close.
        # Its buffered reader still owns the socket until the body is consumed.
        response_socket = None

        def _abort_on_deadline() -> None:
            timed_out.set()
            with conn_lock:
                sock = response_socket or conn.sock
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    try:
                        sock.close()
                    except OSError:
                        pass

        timer = threading.Timer(max(0.0, remaining), _abort_on_deadline)
        timer.daemon = True
        timer.start()

        try:
            conn.connect()
            if timed_out.is_set() or self._mono() >= effective_deadline:
                return self._make_error("vlm_timeout")

            rem = effective_deadline - self._mono()
            if rem <= 0.0:
                return self._make_error("vlm_timeout")
            if conn.sock is not None:
                conn.sock.settimeout(rem)

            conn.request("POST", self._endpoint_path, body=body_bytes, headers=headers)
            response_socket = conn.sock
            resp = conn.getresponse()

            if timed_out.is_set() or self._mono() >= effective_deadline:
                return self._make_error("vlm_timeout")

            status = int(resp.status)
            if status == 502:
                return self._make_error("vlm_upstream_502", http_status=502)
            if status != 200:
                return self._make_error("vlm_upstream_error", http_status=status)

            encoding = resp.getheader("Content-Encoding")
            if encoding is not None and encoding.strip().lower() not in ("", "identity"):
                return self._make_error("vlm_invalid_response", http_status=status)

            cl_header = resp.getheader("Content-Length")
            if cl_header is not None:
                try:
                    cl_val = int(cl_header.strip())
                except ValueError:
                    return self._make_error("vlm_invalid_response", http_status=status)
                if cl_val < 0 or cl_val > MAX_UPSTREAM_BYTES:
                    return self._make_error("vlm_invalid_response", http_status=status)

            chunks: list[bytes] = []
            total = 0
            while True:
                rem = effective_deadline - self._mono()
                if timed_out.is_set() or rem <= 0.0:
                    return self._make_error("vlm_timeout")
                if conn.sock is not None:
                    conn.sock.settimeout(rem)
                chunk = resp.read(_READ_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_UPSTREAM_BYTES:
                    return self._make_error("vlm_invalid_response", http_status=status)
                chunks.append(chunk)

            if timed_out.is_set() or self._mono() >= effective_deadline:
                return self._make_error("vlm_timeout")

            raw_body = b"".join(chunks)
            try:
                content, pt, ct, tt = _parse_chat_completion(raw_body)
            except (ValueError, UnicodeDecodeError):
                return self._make_error("vlm_invalid_response", http_status=status)

            return VlmOutcome(
                content=content,
                error=None,
                http_status=status,
                prompt_tokens=pt,
                completion_tokens=ct,
                total_tokens=tt,
                model=self.config.model,
                prompt_version=CENTER_PROMPT_VERSION,
            )
        except (TimeoutError, socket.timeout):
            return self._make_error("vlm_timeout")
        except (http.client.HTTPException, OSError, ssl.SSLError):
            if timed_out.is_set() or self._mono() >= effective_deadline:
                return self._make_error("vlm_timeout")
            return self._make_error("vlm_upstream_error")
        finally:
            timer.cancel()
            with conn_lock:
                try:
                    conn.close()
                except OSError:
                    pass
