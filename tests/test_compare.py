import pytest
from shapely.geometry import box

from wroclaw_lidar.compare import area_counts, blocks, match, metrics


def test_wall_sharing_and_duplicate_matches() -> None:
    ref = [box(0, 0, 5, 10), box(5, 0, 10, 10), box(10, 10, 15, 15)]
    roofs = [box(0, 0, 10, 10)]
    counts, rows = match(roofs, ref)
    assert counts["matched"] == 1 and metrics(counts)["f1"] == 0.5
    assert rows[0]["reason"] == "possible merge"
    assert len(blocks(ref)) == 2
    merged, _ = match(roofs, blocks(ref))
    assert metrics(merged)["f1"] == pytest.approx(2 / 3)
    assert area_counts(roofs, ref) == (400, 500)
    tied, _ = match(roofs * 2, roofs)
    assert tied["matched"] == 1


def test_disjoint_and_empty() -> None:
    item = box(0, 0, 2, 2)
    assert area_counts([], []) == (0, 0)
    assert area_counts([item], []) == (0, 16)
    counts, rows = match([item], [box(3, 3, 4, 4)])
    assert metrics(counts)["f1"] == 0 and rows[0]["best_iou"] == 0
    assert metrics(match([], [])[0])["precision"] is None
