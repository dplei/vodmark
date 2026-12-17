from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

from vodmark.center import load_center_config, run_center_server
from vodmark.formatter import (
    format_bilibili_chapters,
    format_identify_bilibili,
    format_identify_json,
    format_json,
)
from vodmark.models import (
    SUPPORTED_GAMES,
    AnalysisResult,
    ExtractionTimeoutError,
    PipelineConfig,
    validate_game,
)
from vodmark.server import run_server
from vodmark.sources.bilibili import analyze_bilibili_videoshot
from vodmark.sources.local import (
    analyze_local_video,
    extract_local_video,
    validate_pipeline_config,
)
from vodmark.vlm import VLMConfig, identify_hud_image, identify_probe_result

_BVID_RE = re.compile(r"^BV[0-9A-Za-z]{10}$")


def _extract_bvid(target: str) -> str | None:
    if _BVID_RE.match(target):
        return target
    m = re.search(r"(BV[0-9A-Za-z]{10})", target)
    return m.group(1) if m and "bilibili.com" in target else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vodmark",
        description="Fast, low-token chapter & champion marker for gaming VODs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1) One-shot analyze (backward-compatible)
    p_analyze = sub.add_parser(
        "analyze",
        help="Analyze a local video file or Bilibili BV ID / URL.",
    )
    p_analyze.add_argument("target", help="Local video path, BV ID (e.g. BV1RaUFzcEsW), or Bilibili URL.")
    p_analyze.add_argument("--part", type=int, default=1, help="Bilibili part number (default: 1).")
    p_analyze.add_argument(
        "--min-duration",
        type=int,
        default=600,
        help="Skip videos shorter than this duration in seconds (default: 600).",
    )
    p_analyze.add_argument(
        "--step",
        type=int,
        default=60,
        help="Coarse seek interval in seconds for local videos (default: 60).",
    )
    p_analyze.add_argument(
        "--game",
        default="lol",
        help=f"Target game ({', '.join(SUPPORTED_GAMES)}; default: lol).",
    )
    p_analyze.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Parallel ffmpeg worker count for local coarse scan (default: 2).",
    )
    p_analyze.add_argument(
        "--timeout",
        type=float,
        default=45.0,
        help="Global extraction timeout budget in seconds (default: 45.0; <=0 disables).",
    )
    p_analyze.add_argument(
        "--vlm",
        action="store_true",
        help="Enable single-call OpenAI-compatible VLM champion recognition (local videos).",
    )
    p_analyze.add_argument("--vlm-model", default=None, help="Override VLM model slug.")
    p_analyze.add_argument("--save-hud", default=None, help="Optional path to save stacked HUD JPEG.")
    p_analyze.add_argument(
        "--format",
        choices=["json", "bilibili"],
        default="json",
        help="Output format (default: json).",
    )

    # 2) Stage-1 keyless local extraction (edge nodes / Lubic-Agent)
    p_extract = sub.add_parser(
        "extract",
        help="Keyless, 0-token local extraction producing segments.json and a compact stacked HUD JPEG.",
    )
    p_extract.add_argument("video", help="Local video file path.")
    p_extract.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for segments.json and hud.jpg.",
    )
    p_extract.add_argument(
        "--hud-out",
        default=None,
        help="Explicit path for stacked HUD JPEG (overrides <out-dir>/hud.jpg).",
    )
    p_extract.add_argument(
        "--json-out",
        default=None,
        help="Explicit path for segments JSON (overrides <out-dir>/segments.json).",
    )
    p_extract.add_argument(
        "--step",
        type=int,
        default=60,
        help="Coarse seek interval in seconds (default: 60; 120 for faster scans).",
    )
    p_extract.add_argument(
        "--min-duration",
        type=int,
        default=600,
        help="Skip videos shorter than this duration in seconds (default: 600).",
    )
    p_extract.add_argument(
        "--max-hud-bytes",
        type=int,
        default=100_000,
        help="Target maximum size in bytes for stacked HUD JPEG (default: 100000).",
    )
    p_extract.add_argument(
        "--game",
        default="lol",
        help=f"Target game ({', '.join(SUPPORTED_GAMES)}; default: lol).",
    )
    p_extract.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Parallel ffmpeg worker count for coarse scan (default: 2).",
    )
    p_extract.add_argument(
        "--timeout",
        type=float,
        default=45.0,
        help="Global extraction timeout budget in seconds (default: 45.0; <=0 disables).",
    )
    p_extract.add_argument(
        "--frame-timeout",
        type=float,
        default=10.0,
        help="Per-call ffmpeg/ffprobe timeout in seconds (default: 10.0).",
    )

    # 3) Stage-2 centralized/keyed VLM champion identification
    p_identify = sub.add_parser(
        "identify",
        help="Identify champions from a stacked HUD image (or backfill an extracted segments.json).",
    )
    p_identify.add_argument(
        "hud_image",
        nargs="?",
        default=None,
        help="Path to stacked HUD JPEG (optional when --probe provides hud_image_path).",
    )
    p_identify.add_argument(
        "--games",
        type=int,
        default=None,
        help="Number of games stacked in hud_image (required without --probe).",
    )
    p_identify.add_argument(
        "--probe",
        default=None,
        help="Path to segments.json produced by `vodmark extract`; auto-loads HUD path and backfills champions.",
    )
    p_identify.add_argument(
        "--out",
        default=None,
        help="Optional path to write the output JSON (supports in-place update of --probe).",
    )
    p_identify.add_argument("--vlm-model", default=None, help="Override VLM model slug.")
    p_identify.add_argument(
        "--vlm-timeout",
        type=float,
        default=45.0,
        help="HTTP timeout for the VLM API request in seconds (default: 45.0).",
    )
    p_identify.add_argument(
        "--format",
        choices=["json", "bilibili"],
        default="json",
        help="Output format (default: json).",
    )

    # 4) Co-located Sidecar HTTP server
    p_serve = sub.add_parser(
        "serve",
        help="Run the local Sidecar HTTP service (GET /health, POST /v1/extract, POST /v2/extract).",
    )
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_serve.add_argument("--port", type=int, default=8090, help="Bind port (default: 8090).")
    p_serve.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Parallel ffmpeg worker count per extraction (default: 2).",
    )
    p_serve.add_argument(
        "--max-concurrency",
        type=int,
        default=2,
        help="Maximum concurrent extraction requests (default: 2).",
    )
    p_serve.add_argument(
        "--allowed-dir",
        default=None,
        help="Root directory restricting readable video_path values (required for /v2/extract).",
    )

    # 5) Central resolution HTTP server
    p_center = sub.add_parser(
        "center",
        help="Run the central HTTP resolution service (GET /health, POST /v1/identify, POST /v2/resolve).",
    )
    p_center.add_argument("--host", default=None, help="Bind host (default: 127.0.0.1).")
    p_center.add_argument("--port", type=int, default=None, help="Bind port (default: 8091).")
    p_center.add_argument("--index", default=None, help="Path to offline Data Dragon .npz icon index.")
    p_center.add_argument("--data-dir", default=None, help="Path to writable SQLite data directory.")
    p_center.add_argument("--config", default=None, help="Optional path to strict trusted JSON config file.")
    p_center.add_argument(
        "--max-concurrency",
        type=int,
        default=None,
        help="Maximum concurrent resolution requests (default: 4).",
    )
    return parser


def _handle_analyze(args: argparse.Namespace) -> int:
    validate_game(args.game)
    cfg = PipelineConfig(
        game=args.game,
        min_duration_sec=args.min_duration,
        coarse_step_sec=args.step,
        max_workers=args.workers,
        total_timeout_sec=args.timeout,
        enable_vlm=args.vlm,
        save_hud_path=args.save_hud,
    )
    validate_pipeline_config(cfg)
    bvid = _extract_bvid(args.target)
    if bvid:
        if args.vlm:
            print(
                "Note: --vlm is skipped in bilibili videoshot mode (480x270 sprites are too blurry for champion recognition).",
                file=sys.stderr,
            )
        result = analyze_bilibili_videoshot(bvid, part=args.part, config=cfg)
    else:
        vlm_cfg = VLMConfig.from_env(model_override=args.vlm_model) if args.vlm else None
        result = analyze_local_video(args.target, config=cfg, vlm_config=vlm_cfg)

    if args.format == "bilibili":
        print(format_bilibili_chapters(result))
    else:
        print(format_json(result))
    return 0


def _handle_extract(args: argparse.Namespace) -> int:
    validate_game(args.game)
    cfg = PipelineConfig(
        game=args.game,
        min_duration_sec=args.min_duration,
        coarse_step_sec=args.step,
        max_workers=args.workers,
        frame_timeout_sec=args.frame_timeout,
        total_timeout_sec=args.timeout,
        max_hud_bytes=args.max_hud_bytes,
        enable_vlm=False,
    )
    validate_pipeline_config(cfg)
    result = extract_local_video(
        args.video,
        config=cfg,
        out_dir=args.out_dir,
        hud_out=args.hud_out,
        json_out=args.json_out,
    )
    print(format_json(result))
    return 0


def _handle_serve(args: argparse.Namespace) -> int:
    logging.basicConfig()
    logging.getLogger("vodmark.extraction").setLevel(logging.INFO)
    return run_server(
        host=args.host,
        port=args.port,
        workers=args.workers,
        max_concurrency=args.max_concurrency,
        allowed_dir=args.allowed_dir,
    )


def _handle_center(args: argparse.Namespace) -> int:
    logging.basicConfig()
    logging.getLogger("vodmark.center").setLevel(logging.INFO)
    cfg = load_center_config(
        config_path=args.config,
        host=args.host,
        port=args.port,
        index=args.index,
        data_dir=args.data_dir,
        max_concurrency=args.max_concurrency,
    )
    return run_center_server(cfg)


def _handle_identify(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if not args.probe and not args.hud_image:
        parser.error("identify requires either <hud_image> --games <N> or --probe <segments.json>.")

    if args.probe:
        probe_path = Path(args.probe).expanduser().resolve()
        if not probe_path.is_file():
            raise FileNotFoundError(f"Probe JSON not found: {probe_path}")
        raw = json.loads(probe_path.read_text(encoding="utf-8"))
        probe = AnalysisResult.from_dict(raw)

        if not probe.skipped and probe.segments:
            hud_override = args.hud_image
            if not hud_override and probe.hud_image_path:
                raw_hud = Path(probe.hud_image_path)
                if not raw_hud.is_absolute() and not raw_hud.is_file():
                    candidate = probe_path.parent / raw_hud
                    if candidate.is_file():
                        hud_override = str(candidate)
            if hud_override or probe.hud_image_path or probe.hud_strips_count != 0:
                vlm_cfg = VLMConfig.from_env(model_override=args.vlm_model)
                vlm_cfg.timeout_sec = args.vlm_timeout
                probe = identify_probe_result(
                    probe,
                    config=vlm_cfg,
                    hud_image_override=hud_override,
                )

        json_text = format_json(probe)
        if args.out:
            out_path = Path(args.out).expanduser().resolve()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json_text + "\n", encoding="utf-8")

        if args.format == "bilibili":
            print(format_bilibili_chapters(probe))
        else:
            print(json_text)
        return 0

    if args.games is None or args.games <= 0:
        parser.error("identify <hud_image> requires --games <N> with N >= 1.")

    vlm_cfg = VLMConfig.from_env(model_override=args.vlm_model)
    vlm_cfg.timeout_sec = args.vlm_timeout
    hud_path = str(Path(args.hud_image).expanduser().resolve())
    guesses, tokens = identify_hud_image(hud_path, args.games, vlm_cfg)

    json_text = format_identify_json(
        hud_image_path=hud_path,
        game_count=args.games,
        model=vlm_cfg.model,
        guesses=guesses,
        vlm_tokens=tokens,
    )
    if args.out:
        out_path = Path(args.out).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json_text + "\n", encoding="utf-8")

    if args.format == "bilibili":
        print(format_identify_bilibili(guesses))
    else:
        print(json_text)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "analyze":
            return _handle_analyze(args)
        if args.command == "extract":
            return _handle_extract(args)
        if args.command == "identify":
            return _handle_identify(args, parser)
        if args.command == "serve":
            return _handle_serve(args)
        if args.command == "center":
            return _handle_center(args)
        return 1
    except ExtractionTimeoutError as exc:
        print(f"vodmark: error: {exc}", file=sys.stderr)
        return 124
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"vodmark: error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
