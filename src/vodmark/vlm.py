from __future__ import annotations

import base64
import io
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from vodmark.models import AnalysisResult


@dataclass
class VLMConfig:
    base_url: str
    api_key: str
    model: str
    timeout_sec: float = 45.0

    @classmethod
    def from_env(cls, model_override: str | None = None) -> "VLMConfig":
        base_url = (
            os.environ.get("VODMARK_VLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("T630_KEYGW_OPENROUTER_V1_BASE_URL")
            or ""
        ).rstrip("/")
        api_key = (
            os.environ.get("VODMARK_VLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("T630_KEYGW_API_KEY")
            or ""
        )
        model = (
            model_override
            or os.environ.get("VODMARK_VLM_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or "google/gemini-3.5-flash-lite"
        )
        if not base_url or not api_key:
            raise RuntimeError(
                "VLM credentials missing. Set OPENAI_BASE_URL + OPENAI_API_KEY "
                "(or VODMARK_VLM_BASE_URL + VODMARK_VLM_API_KEY, or source T630 KeyGW env)."
            )
        return cls(base_url=base_url, api_key=api_key, model=model)


@dataclass
class ChampionGuess:
    index: int
    champion_zh: str | None
    champion_en: str | None


def _encode_jpeg_data_url(image: Image.Image, quality: int = 85) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _extract_json_payload(text: str) -> dict:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if brace:
            cleaned = brace.group(1)
    return json.loads(cleaned)


def identify_lol_champions(
    stacked_hud: Image.Image,
    game_count: int,
    config: VLMConfig,
) -> tuple[list[ChampionGuess], dict[str, int]]:
    """Identify League of Legends champions from a vertically stacked HUD strip image."""
    data_url = _encode_jpeg_data_url(stacked_hud)
    prompt = (
        f"This image contains {game_count} League of Legends bottom HUD strips stacked vertically "
        f"from top (index 1) to bottom (index {game_count}). "
        "Identify the champion played in each strip primarily by the Passive + Q/W/E/R skill icons "
        "(because portraits may use skins). "
        "Return ONLY valid JSON with no extra text: "
        '{"games":[{"index":1,"champion_zh":"简中常用名","champion_en":"EnglishName"}]}'
    )

    payload = {
        "model": config.model,
        "temperature": 0.0,
        "max_tokens": 512,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
    }

    url = f"{config.base_url}/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "vodmark/0.1",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=config.timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"VLM HTTP {exc.code}: {detail}") from exc

    content = body["choices"][0]["message"]["content"]
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    parsed = _extract_json_payload(str(content))

    guesses: list[ChampionGuess] = []
    for item in parsed.get("games", []):
        guesses.append(
            ChampionGuess(
                index=int(item["index"]),
                champion_zh=item.get("champion_zh"),
                champion_en=item.get("champion_en"),
            )
        )

    usage = body.get("usage") or {}
    tokens = {
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "total_tokens": int(usage.get("total_tokens", 0)),
    }
    return guesses, tokens


def identify_hud_image(
    hud_image_path: str | Path,
    game_count: int,
    config: VLMConfig,
) -> tuple[list[ChampionGuess], dict[str, int]]:
    """Load a stacked HUD JPEG from disk and identify champions in one VLM call."""
    if game_count <= 0:
        raise ValueError(f"game_count must be >= 1, got {game_count}")
    path = Path(hud_image_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"HUD image not found: {path}")
    with Image.open(path) as img:
        return identify_lol_champions(img.convert("RGB"), game_count, config)


def identify_probe_result(
    probe: AnalysisResult,
    *,
    config: VLMConfig,
    hud_image_override: str | Path | None = None,
) -> AnalysisResult:
    """Backfill champion/champion_en and vlm_tokens onto an extracted AnalysisResult."""
    if probe.skipped or not probe.segments:
        return probe

    raw_hud_path = hud_image_override or probe.hud_image_path
    if not raw_hud_path:
        raise ValueError(
            "Probe JSON does not specify 'hud_image_path' and no HUD image path was provided."
        )

    game_count = probe.hud_strips_count if probe.hud_strips_count > 0 else len(probe.segments)
    guesses, tokens = identify_hud_image(raw_hud_path, game_count, config)
    by_idx = {g.index: g for g in guesses}
    for seg in probe.segments:
        if seg.index in by_idx:
            seg.champion = by_idx[seg.index].champion_zh
            seg.champion_en = by_idx[seg.index].champion_en
    probe.vlm_tokens = tokens
    return probe
