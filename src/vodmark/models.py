from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


SCHEMA_VERSION = "1.0"
SUPPORTED_GAMES: tuple[str, ...] = ("lol",)


class ExtractionTimeoutError(TimeoutError):
    """Raised when local VOD extraction exceeds its total timeout budget."""


class ExtractionCancelledError(RuntimeError):
    """Raised when an extraction is cancelled (e.g. during server shutdown)."""


def validate_game(game: str) -> str:
    """Validate that the requested game is supported."""
    if not isinstance(game, str) or game not in SUPPORTED_GAMES:
        supported = ", ".join(SUPPORTED_GAMES)
        raise ValueError(f"Unsupported game {game!r}. Supported games: {supported}")
    return game


@dataclass
class GameSegment:
    """A detected match segment within a VOD."""

    index: int
    start_sec: int
    end_sec: int
    confidence: float = 1.0
    detection_method: str = "clock_ocr"
    champion: str | None = None
    champion_en: str | None = None
    continues_from_prev_part: bool = False
    continues_to_next_part: bool = False
    sample_count: int = 0

    @property
    def duration_sec(self) -> int:
        return max(0, self.end_sec - self.start_sec)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GameSegment":
        return cls(
            index=int(data["index"]),
            start_sec=int(data["start_sec"]),
            end_sec=int(data["end_sec"]),
            confidence=float(data.get("confidence", 1.0)),
            detection_method=str(data.get("detection_method", "clock_ocr")),
            champion=data.get("champion"),
            champion_en=data.get("champion_en"),
            continues_from_prev_part=bool(data.get("continues_from_prev_part", False)),
            continues_to_next_part=bool(data.get("continues_to_next_part", False)),
            sample_count=int(data.get("sample_count", 0)),
        )


@dataclass
class PipelineConfig:
    """Runtime configuration for VOD analysis."""

    game: str = "lol"
    min_duration_sec: int = 600
    coarse_step_sec: int = 60
    max_workers: int = 2
    frame_timeout_sec: float = 10.0
    total_timeout_sec: float = 45.0
    cluster_tolerance_sec: int = 15
    min_cluster_samples: int = 2
    gap_merge_sec: int = 48
    min_game_duration_sec: int = 120
    enable_vlm: bool = False
    save_hud_path: str | None = None
    max_hud_bytes: int = 100_000
    v2: bool = False


@dataclass
class AnalysisResult:
    """Structured output of a vodmark run."""

    source: str
    source_type: str  # "local" | "bilibili_videoshot"
    duration_sec: int
    game: str = "lol"
    schema_version: str = SCHEMA_VERSION
    skipped: bool = False
    skip_reason: str | None = None
    elapsed_sec: float = 0.0
    vlm_tokens: dict[str, int] | None = None
    hud_image_path: str | None = None
    hud_strips_count: int = 0
    hud_strip_segment_indices: list[int] = field(default_factory=list)
    segments: list[GameSegment] = field(default_factory=list)
    partial: bool = False
    adaptive: bool = False
    partial_reasons: list[str] = field(default_factory=list)
    planned_samples: int = 0
    attempted_samples: int = 0
    successful_samples: int = 0
    effective_step_sec: int = 0
    stage_timings: dict[str, float] = field(default_factory=dict)
    sparse_flv: bool = False
    sparse_fallback_reason: str | None = None
    excluded_reasons: list[str] = field(default_factory=list)
    failure_reason: str | None = None

    def mark_partial(self, reason: str) -> None:
        self.partial = True
        if reason not in self.partial_reasons:
            self.partial_reasons.append(reason)

    def record_exclusion(self, reason: str) -> None:
        if reason not in self.excluded_reasons:
            self.excluded_reasons.append(reason)

    def diagnostics(self) -> dict[str, Any]:
        return {
            "partial": self.partial,
            "adaptive": self.adaptive,
            "partial_reasons": self.partial_reasons,
            "planned_samples": self.planned_samples,
            "attempted_samples": self.attempted_samples,
            "successful_samples": self.successful_samples,
            "effective_step_sec": self.effective_step_sec,
            "stage_timings": self.stage_timings,
            "elapsed_sec": self.elapsed_sec,
            "sparse_flv": self.sparse_flv,
            "sparse_fallback_reason": self.sparse_fallback_reason,
            "excluded_reasons": self.excluded_reasons,
            "failure_reason": self.failure_reason,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AnalysisResult":
        raw_segments = data.get("segments") or []
        raw_tokens = data.get("vlm_tokens")
        vlm_tokens = (
            {str(k): int(v) for k, v in raw_tokens.items()}
            if isinstance(raw_tokens, dict)
            else None
        )
        raw_indices = data.get("hud_strip_segment_indices") or []
        return cls(
            source=str(data["source"]),
            source_type=str(data.get("source_type", "local")),
            duration_sec=int(data["duration_sec"]),
            game=str(data.get("game", "lol")),
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
            partial=bool(data.get("partial", False)),
            adaptive=bool(data.get("adaptive", False)),
            partial_reasons=list(data.get("partial_reasons") or []),
            planned_samples=int(data.get("planned_samples", 0)),
            attempted_samples=int(data.get("attempted_samples", 0)),
            successful_samples=int(data.get("successful_samples", 0)),
            effective_step_sec=int(data.get("effective_step_sec", 0)),
            stage_timings=dict(data.get("stage_timings") or {}),
            sparse_flv=bool(data.get("sparse_flv", False)),
            sparse_fallback_reason=data.get("sparse_fallback_reason"),
            excluded_reasons=list(data.get("excluded_reasons") or []),
            failure_reason=data.get("failure_reason"),
            skipped=bool(data.get("skipped", False)),
            skip_reason=data.get("skip_reason"),
            elapsed_sec=float(data.get("elapsed_sec", 0.0)),
            vlm_tokens=vlm_tokens,
            hud_image_path=data.get("hud_image_path"),
            hud_strips_count=int(data.get("hud_strips_count", 0)),
            hud_strip_segment_indices=[int(i) for i in raw_indices],
            segments=[GameSegment.from_dict(item) for item in raw_segments],
        )
