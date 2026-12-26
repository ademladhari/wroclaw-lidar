import numpy as np
import pytest

from wroclaw_lidar.quality import confusion, scores


def test_confusion_orientation_and_kappa() -> None:
    matrix = confusion(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 0]))
    assert matrix[1, 0] == 1 and matrix[0, 1] == 0
    values = scores(matrix)
    assert values["iou"] == [2 / 3, 1 / 2, None, None, None]
    assert values["accuracy"] == 0.75
    assert values["kappa"] == pytest.approx(0.5)


def test_single_class_repeat() -> None:
    data = np.array([3, 3])
    assert scores(confusion(data, data))["kappa"] is None
    with pytest.raises(ValueError):
        scores(np.zeros((5, 5)))
