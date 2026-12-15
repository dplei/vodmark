from __future__ import annotations

import re
import threading
from typing import Protocol

from PIL import Image

from vodmark.models import ExtractionTimeoutError

_CLOCK_RE = re.compile(r"\b(\d{1,2})\s*[:.;]\s*(\d{2})\b")


def parse_clock_text(text: str) -> tuple[int, str] | None:
    """Parse an in-game MM:SS clock string into (seconds, matched_str)."""
    for match in _CLOCK_RE.finditer(text):
        mm = int(match.group(1))
        ss = int(match.group(2))
        if 0 <= mm < 90 and 0 <= ss < 60:
            return mm * 60 + ss, f"{mm:02d}:{ss:02d}"
    return None


class ClockOCR(Protocol):
    """Protocol for pluggable clock OCR backends."""

    def read_clock(self, crop: Image.Image) -> tuple[int, str] | None: ...


class RapidClockOCR:
    """Cross-platform ONNX OCR backend via rapidocr-onnxruntime."""

    def __init__(
        self,
        *,
        intra_op_num_threads: int = 1,
        inter_op_num_threads: int = 1,
    ) -> None:
        from rapidocr_onnxruntime import RapidOCR

        self._lock = threading.Lock()
        self._engine = RapidOCR(
            intra_op_num_threads=intra_op_num_threads,
            inter_op_num_threads=inter_op_num_threads,
        )

    def read_clock(
        self,
        crop: Image.Image,
        *,
        timeout_sec: float | None = None,
    ) -> tuple[int, str] | None:
        import numpy as np

        # Upscale small crops slightly to improve digit clarity.
        if crop.height < 80:
            scale = max(2, int(80 / max(1, crop.height)))
            crop = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.LANCZOS)
        arr = np.array(crop.convert("RGB"))
        if timeout_sec is not None:
            acquired = self._lock.acquire(timeout=max(0.0, timeout_sec))
            if not acquired:
                raise ExtractionTimeoutError("Timed out waiting for OCR engine lock.")
        else:
            self._lock.acquire()
        try:
            result, _ = self._engine(arr)
        finally:
            self._lock.release()
        if not result:
            return None
        joined = " ".join(str(item[1]) for item in result if len(item) >= 2)
        return parse_clock_text(joined)
