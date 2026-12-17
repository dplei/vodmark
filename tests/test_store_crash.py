"""Tier 2 subprocess crash-recovery and cross-process exclusivity tests for vodmark.store."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from vodmark import icons
from vodmark.resolve import Resolver
from vodmark.store import CenterStore, StoreLockError, VlmOutcome, VlmRequest

_CHILD_SCRIPT = r"""
import base64, io, json, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
from vodmark import icons
from vodmark.resolve import Resolver, parse_request
from vodmark.store import CenterStore, StoreLockError, VlmOutcome, VlmRequest

mode = sys.argv[1]
data_dir = Path(sys.argv[2])
send_log = Path(sys.argv[3])
part_id = sys.argv[4]
rows = json.loads(sys.argv[5])

pixels = np.random.default_rng(42).integers(0, 255, (3, 4, 8, 8, 3), dtype=np.uint8)
idx = icons.Index("15.1.1", ["Sylas", "Jayce", "Jax"], ["塞拉斯", "杰斯", "贾克斯"], pixels)

hud = Image.new("RGB", (800, 200 * len(rows)))
for pos, hero in enumerate(rows):
    if hero is not None:
        for i, tile in enumerate(idx.icons[hero]):
            hud.paste(Image.fromarray(tile).resize((40, 40)), (320 + i * 50, 110 + pos * 200))
buf = io.BytesIO()
hud.save(buf, "JPEG", quality=85)
b64 = base64.b64encode(buf.getvalue()).decode("ascii")

req = {
    "part_id": part_id,
    "profile": "lol",
    "duration_sec": 800,
    "extraction": {
        "version": 2,
        "status": "ready",
        "timeline": [
            {"start_sec": i * 100, "end_sec": i * 100 + 95, "title": None}
            for i in range(len(rows))
        ],
        "payload": {
            "payload_version": 1,
            "profile": "lol",
            "extractor_version": "lol-1",
            "duration_sec": 800,
            "hud_jpeg_base64": b64,
            "hud_timeline_indices": list(range(len(rows))),
        },
    },
}
mat = parse_request(json.dumps(req).encode("utf-8"))

if mode == "lock_probe":
    try:
        s = CenterStore(data_dir, idle_cleanup_interval_sec=None)
        s.close()
        sys.exit(0)
    except StoreLockError:
        sys.exit(42)

class CrashBeforeReserveResolver(Resolver):
    def prepare(self, material):
        os._exit(91)

def vlm_cb(vlm_req: VlmRequest) -> VlmOutcome:
    if mode == "crash_after_reserve_before_send":
        os._exit(92)
    # Record simulated upstream receipt before any crash.
    with open(send_log, "a", encoding="utf-8") as f:
        f.write("sent\n")
        f.flush()
        os.fsync(f.fileno())
    if mode == "crash_after_receipt_before_final":
        os._exit(93)
    return VlmOutcome(
        content=json.dumps({"games": [{"index": 1, "is_lol": True, "champion_en": "Jayce", "champion_zh": "杰斯"}]}),
        http_status=200,
        prompt_tokens=10,
        completion_tokens=5,
        total_tokens=15,
    )

res_obj = CrashBeforeReserveResolver(idx) if mode == "crash_before_reserve" else Resolver(idx)
store = CenterStore(data_dir, daily_quota=10, idle_cleanup_interval_sec=None)
ans = store.resolve(mat, res_obj, vlm=vlm_cb)
if mode == "crash_after_final_before_reply":
    os._exit(94)
store.close()
print(json.dumps(ans, ensure_ascii=False))
"""


def _run_child(mode: str, data_dir: Path, send_log: Path, part_id: str, rows: list[int | None]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", _CHILD_SCRIPT, mode, str(data_dir), str(send_log), part_id, json.dumps(rows)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def _send_count(send_log: Path) -> int:
    if not send_log.exists():
        return 0
    return len([line for line in send_log.read_text(encoding="utf-8").splitlines() if line.strip()])


def _make_index() -> icons.Index:
    pixels = np.random.default_rng(42).integers(0, 255, (3, 4, 8, 8, 3), dtype=np.uint8)
    return icons.Index("15.1.1", ["Sylas", "Jayce", "Jax"], ["塞拉斯", "杰斯", "贾克斯"], pixels)


def test_cross_process_exclusivity(tmp_path: Path):
    data_dir = tmp_path / "exclusive"
    send_log = tmp_path / "sends.log"
    with CenterStore(data_dir, idle_cleanup_interval_sec=None):
        proc = _run_child("lock_probe", data_dir, send_log, "p", [0])
        assert proc.returncode == 42

    # Once closed, another process can open cleanly.
    proc2 = _run_child("lock_probe", data_dir, send_log, "p", [0])
    assert proc2.returncode == 0


def test_hard_exit_before_reservation_recovers_and_completes(tmp_path: Path):
    data_dir = tmp_path / "crash_before_res"
    send_log = tmp_path / "sends.log"
    proc = _run_child("crash_before_reserve", data_dir, send_log, "p-before", [0, None])
    assert proc.returncode == 91
    assert _send_count(send_log) == 0

    # Restarting recovers unreserved work so it can be cleanly processed once.
    proc2 = _run_child("normal", data_dir, send_log, "p-before", [0, None])
    assert proc2.returncode == 0, proc2.stderr
    ans = json.loads(proc2.stdout)
    assert ans["status"] == "completed"
    assert [t["title"] for t in ans["timeline"]] == ["塞拉斯", "杰斯"]
    assert _send_count(send_log) == 1

    with CenterStore(data_dir, idle_cleanup_interval_sec=None) as store:
        assert store.daily_usage()["requests"] == 1


@pytest.mark.parametrize(
    ("mode", "exit_code", "expected_sends", "rows", "expected_status", "expected_titles"),
    [
        ("crash_after_reserve_before_send", 92, 0, [0, None], "partial", ["塞拉斯", None]),
        ("crash_after_reserve_before_send", 92, 0, [None], "failed", []),
        ("crash_after_receipt_before_final", 93, 1, [0, None], "partial", ["塞拉斯", None]),
    ],
)
def test_hard_exit_after_reservation_becomes_vlm_outcome_unknown(
    tmp_path: Path,
    mode: str,
    exit_code: int,
    expected_sends: int,
    rows: list[int | None],
    expected_status: str,
    expected_titles: list[str | None],
):
    data_dir = tmp_path / f"dir_{mode}_{len(rows)}"
    send_log = tmp_path / f"sends_{mode}_{len(rows)}.log"
    proc = _run_child(mode, data_dir, send_log, "p-reserved", rows)
    assert proc.returncode == exit_code
    assert _send_count(send_log) == expected_sends

    # Restart and replay -> must finalize as vlm_outcome_unknown, never re-send, never double-charge.
    proc2 = _run_child("normal", data_dir, send_log, "p-reserved", rows)
    assert proc2.returncode == 0, proc2.stderr
    ans = json.loads(proc2.stdout)
    assert (ans["status"], ans["reason"]) == (expected_status, "vlm_outcome_unknown")
    assert [t["title"] for t in ans["timeline"]] == expected_titles
    assert _send_count(send_log) == expected_sends

    with CenterStore(data_dir, idle_cleanup_interval_sec=None) as store:
        usage = store.daily_usage()
        assert usage["requests"] == 1
        assert usage["usage_unknown_count"] == 1


def test_hard_exit_after_final_commit_replays_cleanly(tmp_path: Path):
    data_dir = tmp_path / "crash_after_final"
    send_log = tmp_path / "sends.log"
    proc = _run_child("crash_after_final_before_reply", data_dir, send_log, "p-final", [0, None])
    assert proc.returncode == 94
    assert _send_count(send_log) == 1

    # Restart and replay -> returns exact committed completed response with 0 extra sends/charges.
    proc2 = _run_child("normal", data_dir, send_log, "p-final", [0, None])
    assert proc2.returncode == 0, proc2.stderr
    ans = json.loads(proc2.stdout)
    assert ans["status"] == "completed"
    assert [t["title"] for t in ans["timeline"]] == ["塞拉斯", "杰斯"]
    assert _send_count(send_log) == 1

    with CenterStore(data_dir, idle_cleanup_interval_sec=None) as store:
        usage = store.daily_usage()
        assert usage["requests"] == 1
        assert usage["total_tokens"] == 15
