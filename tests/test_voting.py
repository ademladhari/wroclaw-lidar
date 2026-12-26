import numpy as np
import pytest

from wroclaw_lidar.dataset import Array
from wroclaw_lidar.pack import FIELDS
from wroclaw_lidar.voting import vote


def test_overlapping_probabilities_and_ignored_padding() -> None:
    def predict(pos: Array, features: Array) -> Array:
        return np.asarray(np.eye(5)[(features[:, :, 0] > 0).astype(int)])

    a = np.zeros(7, dtype=FIELDS)
    b = np.zeros(3, dtype=FIELDS)
    b["hag"] = 20
    windows = [(np.arange(7), a), (np.arange(6, 9), b)]
    cfg = dict(points=4, passes=2, batch_size=3)
    stats = dict(mean=0.0, std=1.0)
    result, confidence = vote(windows, 9, cfg, stats, predict, [1])
    np.testing.assert_array_equal(result, [0] * 7 + [1, 1])
    np.testing.assert_array_equal(confidence, [1] * 6 + [0.5, 1, 1])
    with pytest.raises(ValueError, match="Missing"):
        vote(windows, 10, cfg, stats, predict, [1])
