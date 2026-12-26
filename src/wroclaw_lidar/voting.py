"""Vote over overlapping tile windows and randomized fixed-size blocks."""

from collections.abc import Callable
from typing import Any

import numpy as np

from .dataset import Array, transform


def vote(
    windows: list[tuple[Array, Array]],
    n: int,
    config: dict[str, Any],
    stats: dict[str, float],
    predict: Callable[[Array, Array], Array],
    seed: list[int],
) -> tuple[Array, Array]:
    """Window rows have local XY. Global indices identify shared returns across windows."""
    k = config["points"]
    rng = np.random.default_rng(seed)
    sums = np.zeros((n, 5), np.float32)
    counts = np.zeros(n, np.int32)
    batch: list[tuple[Array, Array, Array]] = []

    def flush() -> None:
        pos, features, _ = zip(*batch, strict=True)
        posterior = predict(np.stack(pos), np.stack(features))
        if posterior.shape != (len(batch), k, 5) or not (
            np.all(posterior >= 0) and np.allclose(posterior.sum(-1), 1, atol=1e-5)
        ):
            raise ValueError("Invalid prediction probabilities")
        for (_, _, ids), values in zip(batch, posterior, strict=True):
            sums[ids] += values[: len(ids)]
            counts[ids] += 1
        batch.clear()

    for indices, points in windows:
        if len(points) != len(indices):
            raise ValueError("Window alignment")
        if not len(points):
            continue
        for _ in range(config["passes"]):
            order = rng.permutation(len(points))
            for start in range(0, len(order), k):
                selected = order[start : start + k]
                padded = selected
                if len(selected) < k:
                    padded = np.concatenate([selected, rng.choice(len(points), k - len(selected))])
                pos, features, _ = transform(points[padded], stats, config)
                batch.append((pos, features, indices[selected]))
                if len(batch) == config["batch_size"]:
                    flush()
    if batch:
        flush()
    if not np.all(counts >= config["passes"]):
        raise ValueError("Missing predictions")
    sums /= counts[:, None]
    return sums.argmax(1).astype(np.uint8), sums.max(1)
