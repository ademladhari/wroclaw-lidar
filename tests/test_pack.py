import numpy as np

from wroclaw_lidar.pack import sample


def test_reservoir_matches_whole_block() -> None:
    values = np.arange(10000)
    keys = np.random.default_rng(42).random(len(values))
    state = None
    for part in np.array_split(values, 33):
        state = sample(state, part, keys[part], 256)
    assert state is not None
    np.testing.assert_array_equal(np.sort(state[1]), np.sort(np.argsort(keys)[:256]))
