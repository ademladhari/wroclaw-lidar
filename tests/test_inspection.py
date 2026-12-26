"""Check the published inventory against the exact locked survey without downloading it."""

import json
from pathlib import Path

from PIL import Image

from wroclaw_lidar.download import LOCK, load
from wroclaw_lidar.inspect import NAMES, OUT


def test_survey_coverage() -> None:
    report = Path("docs/data-report.md").read_text(encoding="utf-8")
    rows = json.loads((OUT / "survey.json").read_text(encoding="utf-8"))["sheets"]
    for row, sheet in zip(rows, load(LOCK), strict=True):
        assert row["sheet"] == sheet.sheet_id and row["district"] == sheet.district
        assert sheet.sheet_id in report and sheet.district in report
        assert row["survey"] == sheet.survey_date
        assert row["vertical_index"] == sheet.height_system
        assert row["crs"] == "EPSG:2177"
        assert sheet.point_count == row["points"] == sum(row["classes"].values())
        left, bottom, right, top = row["bbox"]
        assert row["density"] == sheet.point_count / ((right - left) * (top - bottom))
        assert 0 <= row["overlap"] <= sheet.point_count
    assert len({r["district"] for r in rows}) == len(NAMES)
    for name in NAMES:
        for kind in ("classes", "surface"):
            path = OUT / f"{name}-{kind}.png"
            assert f"(../{path.as_posix()})" in report
            with Image.open(path) as image:
                assert image.info["CRS"] == "EPSG:2177 / PL-EVRF2007-NH"
                assert image.width >= 800 and image.height >= 500
                low, high = image.convert("L").getextrema()
                assert low != high
                image.load()
