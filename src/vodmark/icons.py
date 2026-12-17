"""Central, keyless LoL QWER matcher. No recording access required."""

import argparse
import base64
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import cv2
import numpy as np
from PIL import Image


@dataclass
class Index:
    version: str
    ids: list[str]
    names: list[str]
    icons: np.ndarray


def build(path, version):
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("expected a pinned Data Dragon version")
    root = f"https://ddragon.leagueoflegends.com/cdn/{version}/"

    def fetch(resource):
        with urlopen(root + resource, timeout=30) as response:
            return response.read()

    data = json.loads(fetch("data/zh_CN/championFull.json"))["data"]
    images = [[s["image"] for s in hero["spells"]] for hero in data.values()]
    sprites = sorted({im["sprite"] for row in images for im in row})
    with ThreadPoolExecutor(4) as pool:
        sheets = dict(
            zip(
                sprites,
                pool.map(
                    lambda name: Image.open(
                        io.BytesIO(fetch("img/sprite/" + name))
                    ).convert("RGB"),
                    sprites,
                ),
            )
        )

    def crop(im):
        x, y = im["x"], im["y"]
        sheet = sheets[im["sprite"]]
        return np.asarray(sheet.crop((x, y, x + im["w"], y + im["h"])).resize((8, 8)))

    icons = np.array([[crop(im) for im in row] for row in images])
    if (
        len(data) < 100
        or icons.shape != (len(data), 4, 8, 8, 3)
        or not icons.any(axis=(2, 3, 4)).all()
    ):
        raise ValueError("incomplete QWER library")
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            np.savez(
                tmp,
                version=version,
                ids=list(data),
                names=[h["title"] for h in data.values()],
                icons=icons,
            )
            tmp.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def load(path):
    with np.load(path) as data:
        return Index(
            str(data["version"]),
            data["ids"].tolist(),
            data["names"].tolist(),
            data["icons"],
        )


def features(a):
    # Per-channel centering removes flat backgrounds and uniform cooldown shading.
    a = a.reshape(-1, 64, 3).astype(np.float32)
    a -= a.mean(axis=1, keepdims=True)
    a = a.reshape(len(a), -1)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 60)


def accepts_match(first, second, slots):
    return bool(first >= 0.78 and first - second >= 0.12 and (slots >= 0.68).sum() >= 3)


def match(index, templates, strip):
    width, height = strip.size
    best = np.zeros(len(index.ids), np.float32)
    slots = np.zeros((len(best), 4), np.float32)
    rgb = np.asarray(strip)
    # Normalize the icon side to eight pixels, then search a regular QWER grid.
    for w in range(112, 289, 8):
        small = cv2.resize(
            rgb, (w, round(height * w / width)), interpolation=cv2.INTER_AREA
        )
        windows = np.lib.stride_tricks.sliding_window_view(small, (8, 8), axis=(0, 1))
        x0, x1 = int(w * 0.24), int(w * 0.76)
        boxes = windows[int(len(windows) * 0.25) :, x0:x1].transpose(0, 1, 3, 4, 2)
        patches = features(boxes)
        # Either Q or W can anchor the grid when one slot is obscured.
        limit = min(int(w * 0.30), boxes.shape[1] - 33)
        grid = patches.reshape(*boxes.shape[:2], -1)

        def similarities(slot, start, stop):
            region = grid[:, start:stop].reshape(-1, patches.shape[1])
            return cv2.gemm(region, templates[slot].T, 1, None, 0).reshape(
                len(grid), stop - start, -1
            )

        q = similarities(0, 0, limit)
        second = similarities(1, 9, limit + 11)
        q_hits = np.where(q > 0.55)
        wy, wx, wh = np.where(second > 0.55)
        for step in (9, 9.5, 10, 10.5, 11):
            start = wx - (round(step) - 9)
            valid = (start >= 0) & (start < limit)
            y, x, hero = (
                np.concatenate((left, right[valid]))
                for left, right in zip(q_hits, (wy, start, wh))
            )
            if not len(y):
                continue
            pos = y * boxes.shape[1] + x
            scores = np.stack(
                [q[y, x, hero]]
                + [
                    np.einsum(
                        "ij,ij->i", patches[pos + round(k * step)], templates[k, hero]
                    )
                    for k in (1, 2, 3)
                ],
                axis=1,
            )
            values = np.sort(scores, axis=1)[:, 1:].mean(axis=1)
            for i in np.flatnonzero(values > best[hero]):
                h = hero[i]
                if values[i] > best[h]:
                    best[h], slots[h] = values[i], scores[i]
    order = best.argsort()[::-1]
    first, second = order[:2]
    accepted = accepts_match(best[first], best[second], slots[first])
    return [
        {
            "champion_en": index.ids[i],
            "champion_zh": index.names[i],
            "score": round(float(best[i]), 4),
            "slots": [round(float(v), 4) for v in slots[i]],
        }
        for i in order[:5]
        if best[i] > 0
    ], accepted


def decode_hud(jpeg, count):
    if type(count) is not int or not 1 <= count <= 12:
        raise ValueError("invalid strip count")
    with Image.open(io.BytesIO(jpeg), formats=["JPEG"]) as im:
        w, h = im.size
        if w > 2048 or h * w > 6000000 or not 0.12 <= h / count / w <= 0.65:
            raise ValueError("invalid HUD dimensions")
        if h < count:
            raise ValueError("empty HUD row")
        return im.convert("RGB")


def identify(index, jpeg, count):
    return identify_hud(index, decode_hud(jpeg, count), count)


def identify_hud(index, hud, count, *, include_all_misses=False):
    """Match validated RGB pixels. Preserve the v1 fallback shape by default."""
    w, h = hud.size
    templates = np.stack([features(index.icons[:, i]) for i in range(4)])
    games, remaining, rows, missing = [], [], [], []
    for i in range(count):
        strip = hud.crop((0, round(i * h / count), w, round((i + 1) * h / count)))
        candidates, accepted = match(index, templates, strip)
        rows.append(candidates)
        if accepted:
            games.append({"index": i + 1, **candidates[0]})
        else:
            remaining.append(i + 1)
            missing.append(strip)
    result = dict(version=index.version, games=games, remaining=remaining, rows=rows)
    if missing and (games or include_all_misses):
        combined = Image.new("RGB", (w, sum(s.height for s in missing)))
        y = 0
        for s in missing:
            combined.paste(s, (0, y))
            y += s.height
        buf = io.BytesIO()
        combined.save(buf, "JPEG", quality=92)
        result["fallback"] = base64.b64encode(buf.getvalue()).decode()
    return result


def serve(index, host, port):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/identify":
                return self.send_error(404)
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 524288:
                    return self.send_error(413)
                result = identify(
                    index, self.rfile.read(n), int(self.headers["X-Hud-Rows"])
                )
            except (ValueError, OSError, TypeError, Image.DecompressionBombError):
                return self.send_error(400)
            body = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class Server(HTTPServer):
        def get_request(self):
            sock, addr = super().get_request()
            sock.settimeout(5)
            return sock, addr

    cv2.setNumThreads(1)
    Server((host, port), Handler).serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True, dest="command")
    build_cmd = commands.add_parser("build")
    build_cmd.add_argument("version")
    build_cmd.add_argument("path", type=Path)
    server = commands.add_parser("serve")
    server.add_argument("path", type=Path)
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8091)
    args = parser.parse_args()
    if args.command == "build":
        build(args.path, args.version)
    else:
        serve(load(args.path), args.host, args.port)
