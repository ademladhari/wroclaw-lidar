from pathlib import Path

import laspy
import numpy as np
import pytest
import yaml

from wroclaw_lidar.baseline import CONFIG, GEOMETRY, classify, features, geometry, relief


def test_source_class_never_reaches_features() -> None:
    points = laspy.read(Path(__file__).parent / "fixtures" / "sample.laz").points
    source = geometry(points)
    points.classification = np.zeros(len(points), dtype=np.uint8)
    np.testing.assert_array_equal(source, geometry(points))
    with pytest.raises(ValueError, match="Only coordinates"):
        features(points.array, {})


def test_pdal_geometry_pipeline() -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    x, y = np.mgrid[0:50:0.5, 0:50:0.5]
    a = np.ones(x.size, dtype=GEOMETRY)
    a["X"], a["Y"] = x.ravel(), y.ravel()
    roof = (x > 15) & (x < 25) & (y > 15) & (y < 25)
    a["Z"] = 100 + 0.02 * a["X"] + 7 * roof.ravel()
    data = features(a, cfg)
    pred = classify(data, relief(data), cfg["candidates"][0])
    assert np.mean(pred[roof.ravel()] == 3) > 0.5
    assert np.mean(pred[~roof.ravel()] == 1) > 0.75
