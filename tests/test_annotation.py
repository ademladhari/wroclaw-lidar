from pathlib import Path

import laspy
import numpy as np
import pytest

from wroclaw_lidar.annotation import compare
from wroclaw_lidar.classes import LAS, mapping

SAMPLE = Path(__file__).parent / "fixtures" / "sample.laz"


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
