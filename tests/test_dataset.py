import numpy as np
import pytest
import yaml

from wroclaw_lidar.dataset import Blocks, transform
from wroclaw_lidar.pack import CONFIG, FIELDS, cap_density


def test_density_cap_is_per_cell_across_chunks() -> None:
    rows = np.zeros(13, dtype=FIELDS)
    rows["x"] = [0, 0, 0, 99, 99, 0, 100, 100, 100, 100, 101, 101, 101]
    rows["y"][-1] = 100
    keys = np.arange(13, dtype=float)[::-1]
    first = cap_density(None, rows[:8], keys[:8], 4)
    kept, _ = cap_density(first, rows[8:], keys[8:], 4)
    np.testing.assert_array_equal(kept, [7, 8, 9, 10, 1, 2, 3, 4, 0])
    np.testing.assert_array_equal(kept, cap_density(None, rows, keys, 4)[0])


def test_normalization_and_upright_augmentation() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    points = np.zeros(4, dtype=FIELDS)
    points["x"] = [0, 1250, 2500, 4999]
    points["z"] = [10000, 11000, 12000, 13000]
    points["hag"] = [0, 1000, 2000, 3000]
    points["returns"][:] = [1, 2]
    points["rgb"][0] = 65535
    points["intensity"] = [0, 10, 20, 30]
    stats = {"mean": 15.0, "std": 5.0}
    pos, x, y = transform(points, stats, config)
    assert pos.shape == (4, 3) and x.shape == (4, 7) and y.shape == (4,)
    assert pos[:, 0].min() == -1 and pos[:, 0].max() < 1
    assert np.all((x[:, 2:] >= 0) & (x[:, 2:] <= 1))
    np.testing.assert_array_equal(x[:, 1], [-3, -1, 1, 3])
    for seed in range(10):
        aug, features, _ = transform(points, stats, config, np.random.default_rng(seed))
        assert np.all(np.diff(aug[:, 2]) > 0)
        np.testing.assert_array_equal(features[:, 1:], x[:, 1:])


def test_loader_refuses_holdout() -> None:
    with pytest.raises(ValueError):
        Blocks(CONFIG, "test")
    with pytest.raises(ValueError):
        Blocks(CONFIG, "validation", augment=True)
