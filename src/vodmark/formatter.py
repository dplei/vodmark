from __future__ import annotations

import json
from typing import TYPE_CHECKING

from vodmark.models import SCHEMA_VERSION, AnalysisResult

if TYPE_CHECKING:
    from vodmark.vlm import ChampionGuess


def format_timestamp(seconds: int) -> str:
    """Format seconds as MM:SS (or HH:MM:SS when >= 1 hour)."""
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def format_bilibili_chapters(result: AnalysisResult) -> str:
    """Render Bilibili description jump timestamps."""
    if result.skipped:
        return f"# Skipped: {result.skip_reason}"
    if not result.segments:
        return "# No matches detected"

    lines: list[str] = []
    for seg in result.segments:
        start_str = format_timestamp(seg.start_sec)
        end_str = format_timestamp(seg.end_sec)
        champ = f" {seg.champion}" if seg.champion else ""
        tail = "（跨至下一P）" if seg.continues_to_next_part else f"（至 {end_str}）"
        lines.append(f"{start_str} 第{seg.index}局{champ}{tail}")
    return "\n".join(lines)


def format_json(result: AnalysisResult) -> str:
    return json.dumps(result.to_dict(), ensure_ascii=False, indent=2)


def format_identify_json(
    *,
    hud_image_path: str,
    game_count: int,
    model: str,
    guesses: list[ChampionGuess],
    vlm_tokens: dict[str, int],
) -> str:
    games_out: list[dict[str, object]] = []
    for g in sorted(guesses, key=lambda item: item.index):
        entry: dict[str, object] = {
            "index": g.index,
            "champion": g.champion_zh if g.is_lol else None,
            "champion_en": g.champion_en if g.is_lol else None,
        }
        if not g.is_lol:
            entry["is_lol"] = False
        games_out.append(entry)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "hud_image_path": hud_image_path,
        "game_count": game_count,
        "model": model,
        "games": games_out,
        "vlm_tokens": vlm_tokens,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def format_identify_bilibili(guesses: list[ChampionGuess]) -> str:
    """Render standalone champion list without timestamps."""
    valid = [g for g in sorted(guesses, key=lambda item: item.index) if g.is_lol]
    if not valid:
        return "# No champions identified"
    lines: list[str] = []
    for idx, g in enumerate(valid, start=1):
        name = g.champion_zh or g.champion_en or "未知"
        lines.append(f"第{idx}局 {name}")
    return "\n".join(lines)
