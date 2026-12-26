"""Portable PyG loader for sampled GUGiK cores."""

import io
import json
import os
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]


def transform(
    points: Array,
    stats: dict[str, float],
    config: dict[str, Any],
    rng: np.random.Generator | None = None,
) -> tuple[Array, Array, Array]:
    # Center XY on the tile, Z on its median, and scale all axes identically.
    pos = np.stack([points[c] for c in ("x", "y", "z")], axis=1).astype(np.float32) / 100
    pos[:, :2] -= 25
    pos[:, 2] -= np.median(pos[:, 2])
    height = points["hag"].astype(np.float32) / 100
    if rng is not None:
        if config["rotation"]:
            angle = rng.uniform(-np.pi, np.pi)
            c, s = np.cos(angle), np.sin(angle)
            pos[:, :2] = pos[:, :2] @ np.array([[c, -s], [s, c]])
        if config["reflect"] and rng.random() < 0.5:
            pos[:, 0] *= -1
        factor = rng.uniform(*config["scale"])
        pos *= factor
        height *= factor
        pos += rng.normal(0, config["jitter_m"], pos.shape)
    intensity = (points["intensity"].astype(np.float32) - stats["mean"]) / max(stats["std"], 1e-6)
    features = np.column_stack(
        [height / 25, intensity.clip(-5, 5), points["returns"] / 7, points["rgb"] / 65535]
    ).astype(np.float32)
    return pos / 25, features, points["target"].astype(np.int64)


class Blocks:
    """Map-style dataset for torch_geometric.loader.DataLoader, safe across worker processes."""

    def __init__(self, path: Path, part: str, *, augment: bool = False) -> None:
        if part not in {"train", "validation"} or (augment and part != "train"):
            raise ValueError("Only training blocks may be augmented")
        self.path = path
        self.archive: zipfile.ZipFile | None = None
        self.pid = 0
        with zipfile.ZipFile(path) as f:
            info = json.loads(f.read("manifest.json"))
        if any(b["part"] not in {"train", "validation"} for b in info["blocks"]):
            raise ValueError("Holdout in training archive")
        self.config = info["config"]
        self.stats = info["intensity"]
        self.rows = [b for b in info["blocks"] if b["part"] == part]
        self.augment = augment
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.rows)

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "archive": None}

    def arrays(self, index: int) -> tuple[Array, Array, Array]:
        if self.archive is None or self.pid != os.getpid():
            self.archive = zipfile.ZipFile(self.path)
            self.pid = os.getpid()
        row = self.rows[index]
        points = np.load(io.BytesIO(self.archive.read(row["name"])), allow_pickle=False)
        rng = None
        if self.augment:
            rng = np.random.default_rng([self.config["seed"], self.epoch, index])
        return transform(points, self.stats[row["survey"]], self.config, rng)

    def __getitem__(self, index: int) -> Any:
        import torch
        from torch_geometric.data import Data

        pos, x, y = self.arrays(index)
        return Data(pos=torch.from_numpy(pos), x=torch.from_numpy(x), y=torch.from_numpy(y))

    def close(self) -> None:
        if self.archive is not None:
            self.archive.close()
            self.archive = None
