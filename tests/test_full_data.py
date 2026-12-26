"""Local integration checks when the complete survey has been prepared."""

import hashlib
import json

import numpy as np
import pytest

from wroclaw_lidar.prepare import DEST, SUMMARY
from wroclaw_lidar.tiles import read_tile


@pytest.mark.skipif(not DEST.exists(), reason="requires local GUGiK survey")
def test_processed_views() -> None:
    records = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert len(records) == 25
    for row in records:
        path = DEST / (row["sheet"] + ".npz")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
        with np.load(path) as f:
            assert f["origins"].shape == (160, 2)
            assert np.unpackbits(f["selected"]).sum() == f["histogram"].sum()
            assert f["histogram"][:, [7, 12]].sum() == 0
    points, hag, core = read_tile(6432250, 5664250, "train", buffered=True)
    assert 0 < core.sum() < len(points)
    assert np.all((hag >= -500) & (hag <= 15000))
    assert np.all((points.x >= 6432247) & (points.x < 6432303))
    assert np.all((points.y >= 5664247) & (points.y < 5664303))
    with pytest.raises(ValueError, match="does not own"):
        read_tile(6432250, 5664250, "validation")
