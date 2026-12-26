import json
from pathlib import Path

import laspy
import numpy as np

from wroclaw_lidar.classes import LAS, calculate, mapping
from wroclaw_lidar.prepare import SUMMARY


def test_mapping_on_sample() -> None:
    points = laspy.read(Path(__file__).parent / "fixtures" / "sample.laz")
    table = mapping()
    assert table[np.asarray(points.classification)].tolist() == [0, 1, 2, 2, 2, 3, 0, 0, 0]
    assert table[[1, 8, 9, 31, 255]].tolist() == [0, 0, 4, 0, 0]
    assert table[LAS].tolist() == list(range(5))


def test_no_holdout_information_in_loss() -> None:
    records = json.loads(SUMMARY.read_text(encoding="utf-8"))
    before = calculate(records)
    for record in records:
        for part, counts in record["by_split"].items():
            if part != "train":
                counts[9] += 100000
    after = calculate(records)
    assert before["weights"] == after["weights"]
    assert before["counts"] != after["counts"]
    assert np.isclose(np.mean(before["weights"]), 1)
