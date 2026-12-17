"""Bundled versioned extraction policies for VodMark v2 node profiles."""

from __future__ import annotations

from dataclasses import dataclass

from vodmark.models import PipelineConfig


@dataclass(frozen=True)
class ProfilePolicy:
    """Versioned local extraction policy owned by the VodMark node."""

    profile: str
    extractor_version: str
    min_duration_sec: int
    coarse_step_sec: int
    total_timeout_sec: float
    max_hud_bytes: int
    min_remaining_budget_sec: float = 5.0

    def to_pipeline_config(
        self,
        *,
        workers: int,
        total_timeout_sec: float | None = None,
    ) -> PipelineConfig:
        budget = self.total_timeout_sec if total_timeout_sec is None else float(total_timeout_sec)
        return PipelineConfig(
            game=self.profile,
            min_duration_sec=self.min_duration_sec,
            coarse_step_sec=self.coarse_step_sec,
            max_workers=workers,
            total_timeout_sec=budget,
            max_hud_bytes=self.max_hud_bytes,
            enable_vlm=False,
            v2=True,
        )


LOL_V2_POLICY = ProfilePolicy(
    profile="lol",
    extractor_version="lol-1",
    min_duration_sec=600,
    coarse_step_sec=120,
    total_timeout_sec=40.0,
    max_hud_bytes=100_000,
    min_remaining_budget_sec=5.0,
)

_POLICIES: dict[str, ProfilePolicy] = {
    LOL_V2_POLICY.profile: LOL_V2_POLICY,
}


def get_profile_policy(profile: str) -> ProfilePolicy | None:
    """Return the bundled policy for a supported v2 profile, or None."""
    if not isinstance(profile, str):
        return None
    return _POLICIES.get(profile)
