import numpy as np
import pytest
import yaml

from wroclaw_lidar.buildings import CONFIG, polygonize, predicted


def test_roof_statistics_and_area_cutoff() -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    x, y = np.mgrid[0.25:5:0.5, 0.25:4:0.5]
    roof = (x.ravel() + 2, y.ravel() + 3, np.arange(x.size) / 10 + 3, np.full(x.size, 0.75))
    small = tuple(a[:6] + 9 if n < 2 else a[:6] for n, a in enumerate(roof))
    parts, mask = polygonize([roof, small], (0, 0, 20, 20), cfg)
    assert len(parts) == 1 and mask.sum() == 80
    assert parts[0]["area_m2"] == 20
    assert parts[0]["geometry"].bounds == (2, 3, 7, 7)
    assert parts[0]["point_count"] == 80
    assert parts[0]["roof_med_m"] == pytest.approx(6.95)
    assert parts[0]["roof_max_m"] == pytest.approx(10.9)
    assert parts[0]["confidence"] == 0.75


def test_official_classes_alone_are_rejected() -> None:
    with pytest.raises(ValueError, match="lacks model predictions"):
        list(predicted([CONFIG.parent.parent / "tests/fixtures/sample.laz"], {}))
