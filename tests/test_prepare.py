import json
from collections import Counter
from pathlib import Path

import laspy
import numpy as np
import pytest
import yaml

from wroclaw_lidar.download import CONFIG
from wroclaw_lidar.prepare import CLEAN, clean, masks, partition


def test_ground_height_and_filters() -> None:
    p = laspy.read(Path(__file__).parent / "fixtures" / "sample.laz").points
    terrain = np.full(len(p), 10000)
    terrain[1] = 11000
    valid = np.ones(len(p), dtype=bool)
    valid[3] = False
    idx, hag, dropped = clean(p, terrain, valid, CLEAN.read_text())
    assert idx.tolist() == [0, 2, 4, 5, 7]
    assert hag.tolist() == [100, 30, 800, 1200, -100]
    assert dropped == Counter(noise=1, overlap=1, outlier=1, guard=1)


def test_guard_includes_sheet_edges() -> None:
    cells = {(x, y): int(x >= 800) for x in range(0, 1600, 50) for y in range(0, 500, 50)}
    _, left = masks(cells, 0, 0, 3)
    _, right = masks(cells, 800, 0, 3)
    assert left[:, :797].all() and not left[:, 797:].any()
    assert right[:, 3:].all() and not right[:, :3].any()


def test_frozen_area() -> None:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["split"]
    rows = json.loads(Path("results/inspection/survey.json").read_text(encoding="utf-8"))["sheets"]
    cells = partition(rows, cfg)
    assert Counter(cells.values()) == {0: 2425, 1: 545, 2: 550, 3: 480}
    cfg["validation"].append(cfg["test"][0])
    with pytest.raises(ValueError, match="twice"):
        partition(rows, cfg)
