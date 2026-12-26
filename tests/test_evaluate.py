from pathlib import Path

import numpy as np
import pytest

from wroclaw_lidar import annotation, evaluate


def test_preflight_leaves_missing_labels_sealed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(annotation, "OUTPUT", tmp_path)
    monkeypatch.setattr(annotation, "ACCESS", tmp_path / "access.jsonl")
    with pytest.raises(SystemExit, match="01-stare-miasto"):
        evaluate.checks()
    assert not list(tmp_path.iterdir())


def test_complete_counts_and_missing_classes() -> None:
    matrix = np.zeros((5, 5), dtype=np.int64)
    matrix[0, :2] = [3, 1]
    rows = [dict(part="test", matrices={"randlanet": matrix.tolist()})]
    report = evaluate.summaries(rows, {"test": matrix}, {"test": 4})
    assert report["test"]["randlanet"]["miou"] == 0.375
    assert report["test"]["geometry"]["iou"] == [0.75, 0, None, None, None]
    with pytest.raises(ValueError, match="Incomplete"):
        evaluate.summaries(rows, {"test": matrix}, {"test": 5})
