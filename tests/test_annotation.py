import hashlib
import json
from pathlib import Path

import laspy
import numpy as np
import pytest

from wroclaw_lidar.annotation import compare, verify_originals
from wroclaw_lidar.classes import LAS, mapping

SAMPLE = Path(__file__).parent / "fixtures" / "sample.laz"


def test_original_export_hash(tmp_path: Path) -> None:
    raw = SAMPLE.read_bytes()
    path = tmp_path / "example.laz"
    path.write_bytes(raw)
    row = dict(tile="example", xy=[100, 150], sha256=hashlib.sha256(raw).hexdigest())
    (tmp_path / "manifest.json").write_text(json.dumps(dict(tiles=[row])))
    cfg = dict(tiles={"example": [100, 150]})
    verify_originals(cfg, tmp_path)
    path.write_bytes(raw[:-1])
    with pytest.raises(ValueError, match="original changed"):
        verify_originals(cfg, tmp_path)


def test_reordered_cloud_and_edits() -> None:
    a = laspy.read(SAMPLE)
    a.classification = LAS[mapping()[np.asarray(a.classification)]]
    b = laspy.read(SAMPLE)
    b.points.array[:] = b.points.array[::-1].copy()
    new = np.asarray(a.classification).copy()
    new[3] = 9
    b.classification = new[::-1]
    original, changed = compare(a, b)
    assert np.array_equal(original, a.classification)
    assert np.array_equal(changed, new)


@pytest.mark.parametrize("field", ["X", "Z", "red", "intensity", "classification", "return_number"])
def test_other_changes_rejected(field: str) -> None:
    a = laspy.read(SAMPLE)
    b = laspy.read(SAMPLE)
    a.classification = b.classification = LAS[mapping()[np.asarray(a.classification)]]
    b[field][0] = int(b[field][0]) + 1 if field != "classification" else 31
    with pytest.raises(ValueError):
        compare(a, b)


def test_missing_point_rejected() -> None:
    a = laspy.read(SAMPLE)
    b = laspy.read(SAMPLE)
    b.points = b.points[:-1]
    with pytest.raises(ValueError, match="Point count"):
        compare(a, b)
