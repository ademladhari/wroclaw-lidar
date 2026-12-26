"""Local integration checks when the complete survey has been prepared."""

import hashlib
import json
from pathlib import Path

import laspy
import numpy as np
import pytest
import yaml

from wroclaw_lidar.download import MANIFEST, load
from wroclaw_lidar.infer import CONFIG, header_for, inputs, labelled
from wroclaw_lidar.prepare import DEST, SUMMARY
from wroclaw_lidar.tiles import read_tile


@pytest.mark.skipif(not DEST.exists(), reason="requires local GUGiK survey")
def test_processed_views(tmp_path: Path) -> None:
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
    data = inputs(points, hag, 6432250, 5664250)
    np.testing.assert_array_equal(data["x"], np.rint((np.asarray(points.x) - 6432250) * 100))
    with laspy.open(load(MANIFEST)[0].path) as source:
        header = header_for(source.header, yaml.safe_load(CONFIG.read_text()))
    path = tmp_path / "roundtrip.laz"
    ids = np.arange(len(points), dtype=np.int32) % 5
    probs = np.linspace(0.2, 1, len(points), dtype=np.float32)
    with laspy.open(path, mode="w", header=header) as writer:
        writer.write_points(labelled(points, hag, ids, probs, header))
    result = laspy.read(path)
    for name in points.array.dtype.names:
        np.testing.assert_array_equal(points.array[name], result.points.array[name])
    np.testing.assert_array_equal(result.PredictedClass, ids)
    np.testing.assert_array_equal(result.Confidence, probs)
    np.testing.assert_allclose(result.HeightAboveGround, hag / 100)
    assert result.header.parse_crs(prefer_wkt=False).to_epsg() == 2177
