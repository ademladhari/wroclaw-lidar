"""Check a trained checkpoint on one known training core, separate from evaluation."""

import argparse
import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

from .classes import NAMES, mapping
from .dataset import Array
from .infer import CONFIG, Predictor, inputs
from .tiles import read_tile
from .voting import vote

COLORS = ["#9e94b6", "#d9cdb5", "#59ba90", "#fa8256", "#599eea"]
INK = "#122630"


def plot(rows: Array, truth: Array, pred: Array, path: Path, model: str) -> None:
    image = Image.new("RGB", (1620, 1010), INK)
    draw = ImageDraw.Draw(image)

    def label(x: int, y: int, text: str, size: int, color: str = "#f2f6f1") -> None:
        font = "segoeui.ttf" if platform.system() == "Windows" else "DejaVuSans.ttf"
        draw.text((x, y), text, font=ImageFont.truetype(font, size), fill=color)

    label(48, 31, "Wrocław    /    Stare Miasto", 42)
    label(
        48,
        92,
        "TRAINING AREA     •     50 m × 50 m     /     " + f"{len(rows):,} returns",
        21,
        "#a4bfca",
    )
    label(48, 153, "GUGiK survey classes", 28)
    label(828, 153, model + " predictions", 28)
    x = np.floor(rows["x"].astype(float) * 0.148).astype(int)
    y = 739 - np.floor(rows["y"].astype(float) * 0.148).astype(int)
    order = np.argsort(rows["z"], kind="stable")
    for left, classes in [(48, truth), (828, pred)]:
        tile = Image.new("RGB", (740, 740), "#1c3440")
        layer = ImageDraw.Draw(tile)
        for i in order:
            layer.ellipse((x[i] - 2, y[i] - 2, x[i] + 2, y[i] + 2), fill=COLORS[classes[i]])
        image.paste(tile, (left, 202))
    for j, (color, name) in enumerate(zip(COLORS, NAMES, strict=True)):
        start = 48 + j * 155
        draw.ellipse((start, 969, start + 15, 984), fill=color)
        label(start + 25, 963, name.title(), 20)
    label(828, 963, "Highest return view   /   EPSG:2177   /   Training sample only", 20, "#a4bfca")
    meta = PngImagePlugin.PngInfo()
    meta.add_text("CRS", "EPSG:2177 / PL-EVRF2007-NH")
    image.save(path, pnginfo=meta)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    path = parser.parse_args().run
    metrics = json.loads((path / "metrics.json").read_text())
    if not metrics["complete"] or metrics["smoke"]:
        raise ValueError("A completed full training run is required")
    model = yaml.safe_load((path / "config.yaml").read_text())["model"]
    torch.set_num_threads(4)
    predict = Predictor(path, metrics["checkpoint_sha256"], device="cpu")
    cfg = yaml.safe_load(CONFIG.read_text())
    x, y = 6432050, 5664000
    points, hag, core = read_tile(x, y, "train", buffered=True)
    stats = json.loads(Path("results/blocks.json").read_text())["intensity"]["2025-08-12"]
    window = inputs(points, hag, x, y)
    labels, confidence = vote(
        [(np.arange(len(points)), window)], len(points), cfg, stats, predict, [cfg["seed"], x, y]
    )
    if not np.all(np.isfinite(confidence)):
        raise ValueError("Non-finite probabilities")
    truth = mapping()[np.asarray(points.classification)]
    plot(
        window[core],
        truth[core],
        labels[core],
        path / "training-view.png",
        {"randlanet": "RandLA-Net", "pointnet2": "PointNet++"}[model],
    )
    info = dict(
        run=path.name,
        split="train",
        core_points=int(core.sum()),
        origin=[x, y],
        crs=cfg["crs"],
        hardware=platform.processor(),
        config=CONFIG.as_posix(),
        seed=cfg["seed"],
        date=datetime.now().astimezone().isoformat(),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    (path / "training-view.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
