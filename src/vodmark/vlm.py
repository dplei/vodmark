from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from vodmark.models import AnalysisResult, GameSegment

_JPEG_MAGIC = b"\xff\xd8\xff"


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
    is_lol: bool = True


def _encode_jpeg_data_url(image: Image.Image | bytes, quality: int = 85) -> str:
    if isinstance(image, (bytes, bytearray)):
        b64 = base64.b64encode(bytes(image)).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _extract_json_payload(text: str) -> dict:
    """Extract a JSON object from VLM response text using non-greedy raw_decode scanning."""
    decoder = json.JSONDecoder()
    first_dict: dict | None = None
    pos = 0
    length = len(text)
    while pos < length:
        brace_idx = text.find("{", pos)
        if brace_idx == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(text, brace_idx)
        except json.JSONDecodeError:
            pos = brace_idx + 1
            continue
        if isinstance(obj, dict):
            if "games" in obj:
                return obj
            if first_dict is None:
                first_dict = obj
        pos = end_idx

    if first_dict is not None:
        return first_dict
    raise RuntimeError(f"Failed to parse JSON payload from VLM response: {text[:200]!r}")


def backfill_champions(
    segments: list[GameSegment],
    guesses: list[ChampionGuess],
    hud_strip_segment_indices: list[int] | None = None,
) -> None:
    """Backfill champion names onto segments and drop strips rejected as non-LoL."""
    seg_by_idx = {seg.index: seg for seg in segments}
    rejected_seg_indices: set[int] = set()

    def _resolve_target_idx(guess_index: int) -> int | None:
        if hud_strip_segment_indices:
            if 1 <= guess_index <= len(hud_strip_segment_indices):
                return hud_strip_segment_indices[guess_index - 1]
            return None
        return guess_index

    for guess in guesses:
        target_seg_idx = _resolve_target_idx(guess.index)
        if target_seg_idx is None:
            continue
        target = seg_by_idx.get(target_seg_idx)
        if target is None:
            continue
        if not guess.is_lol:
            rejected_seg_indices.add(target_seg_idx)
            continue
        target.champion = guess.champion_zh
        target.champion_en = guess.champion_en

    if rejected_seg_indices:
        kept = [seg for seg in segments if seg.index not in rejected_seg_indices]
        for new_idx, seg in enumerate(kept, start=1):
            seg.index = new_idx
        segments[:] = kept


def identify_lol_champions(
    stacked_hud: Image.Image | bytes,
    game_count: int,
    config: VLMConfig,
) -> tuple[list[ChampionGuess], dict[str, int]]:
    """Identify League of Legends champions from a vertically stacked HUD strip image."""
    data_url = _encode_jpeg_data_url(stacked_hud)
    prompt = (
        f"This image contains {game_count} candidate League of Legends bottom HUD strips stacked vertically "
        f"from top (index 1) to bottom (index {game_count}). "
        "For each strip, first determine whether it is genuinely a League of Legends player-POV in-game bottom HUD "
        "(showing a single champion portrait + Passive/Q/W/E/R skill icons + HP/mana bar; "
        "set is_lol to false for other games, desktop/chatting screens, or esports/spectator 10-player scoreboards). "
        "If is_lol is true, identify the champion played primarily by the Passive + Q/W/E/R skill icons "
        "(because portraits may use skins). "
        "If is_lol is false, set champion_zh and champion_en to null. "
        "Return ONLY valid JSON with no extra text: "
        '{"games":[{"index":1,"is_lol":true,"champion_zh":"简中常用名","champion_en":"EnglishName"}]}'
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
            raw_body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"VLM HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"VLM request failed: {exc}") from exc

    try:
        body = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"VLM returned invalid JSON response: {exc}") from exc

    if not isinstance(body, dict):
        raise RuntimeError("VLM response body is not a JSON object.")

    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("VLM response missing or empty 'choices'.")

    first_choice = choices[0]
    message = first_choice.get("message") if isinstance(first_choice, dict) else None
    if not isinstance(message, dict) or message.get("content") is None:
        raise RuntimeError("VLM response missing 'message.content'.")

    content = message["content"]
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    if not str(content).strip():
        raise RuntimeError("VLM response returned empty 'message.content'.")

    parsed = _extract_json_payload(str(content))
    raw_games = parsed.get("games")
    if not isinstance(raw_games, list):
        raise RuntimeError("VLM JSON payload missing 'games' list.")

    guesses: list[ChampionGuess] = []
    for item in raw_games:
        if not isinstance(item, dict) or "index" not in item:
            continue
        raw_is_lol = item.get("is_lol")
        is_lol = True if raw_is_lol is None else bool(raw_is_lol)
        guesses.append(
            ChampionGuess(
                index=int(item["index"]),
                champion_zh=item.get("champion_zh") if is_lol else None,
                champion_en=item.get("champion_en") if is_lol else None,
                is_lol=is_lol,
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
    """Load a stacked HUD image from disk and identify champions in one VLM call."""
    if game_count <= 0:
        raise ValueError(f"game_count must be >= 1, got {game_count}")
    path = Path(hud_image_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"HUD image not found: {path}")
    raw_bytes = path.read_bytes()
    if raw_bytes.startswith(_JPEG_MAGIC):
        return identify_lol_champions(raw_bytes, game_count, config)
    with Image.open(io.BytesIO(raw_bytes)) as img:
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
        if probe.hud_strips_count == 0:
            return probe
        raise ValueError(
            "Probe JSON does not specify 'hud_image_path' and no HUD image path was provided."
        )

    if probe.hud_strip_segment_indices:
        game_count = len(probe.hud_strip_segment_indices)
    elif probe.hud_strips_count > 0:
        game_count = probe.hud_strips_count
    else:
        game_count = len(probe.segments)

    guesses, tokens = identify_hud_image(raw_hud_path, game_count, config)
    backfill_champions(probe.segments, guesses, probe.hud_strip_segment_indices)
    probe.vlm_tokens = tokens
    return probe
