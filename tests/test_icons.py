import io

import numpy as np
import pytest
from PIL import Image

from vodmark.icons import Index, identify


@pytest.mark.parametrize("hidden", range(4))
def test_jpeg_matches_three_slots_and_abstains_on_blank_and_tie(hidden):
    rng = np.random.default_rng(42)
    icons = rng.integers(0, 255, (4, 4, 8, 8, 3), dtype=np.uint8)
    index = Index("test", ["Jax", "B", "C", "D"], ["贾克斯", "乙", "丙", "丁"], icons)
    hud = Image.new("RGB", (800, 400))
    for i in range(4):
        if i == hidden:
            continue
        hud.paste(Image.fromarray(icons[0, i]).resize((40, 40)), (320 + i * 50, 110))
    buf = io.BytesIO()
    hud.save(buf, "JPEG", quality=75)
    result = identify(index, buf.getvalue(), 2)
    assert [g["index"] for g in result["games"]] == [1]
    assert result["games"][0]["champion_zh"] == "贾克斯"
    assert result["remaining"] == [2]
    icons[1] = icons[0]
    assert not identify(index, buf.getvalue(), 2)["games"]
