"""Report human corrections and repeatability only after both passes exist."""

import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import laspy
import numpy as np
import yaml
from PIL import Image, PngImagePlugin

from .annotation import CONFIG, INPUT, OUTPUT, compare, log_access, verify_originals
from .classes import NAMES, mapping
from .prepare import Array

DEST = Path("results/quality")


def confusion(actual: Array, comparison: Array) -> Array:
    size = len(NAMES)
    return np.bincount(actual.astype(int) * size + comparison, minlength=size**2).reshape(
        size, size
    )


def scores(matrix: Array) -> dict[str, Any]:
    total = int(matrix.sum())
    if not total:
        raise ValueError("No points")
    actual = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    diag = np.diag(matrix)
    union = actual + predicted - diag
    observed = float(diag.sum() / total)
    chance = float((actual / total) @ (predicted / total))
    return dict(
        matrix=matrix.tolist(),
        accuracy=observed,
        kappa=(observed - chance) / (1 - chance) if chance < 1 else None,
        iou=[float(n / d) if d else None for n, d in zip(diag, union, strict=True)],
    )


def views(cloud: Any, source: Array, target: Array, x: int, y: int, path: Path) -> None:
    palette = np.array(
        [[108, 116, 123], [196, 171, 122], [23, 108, 76], [207, 84, 47], [36, 116, 177]],
        dtype=np.uint8,
    )
    i = np.floor((np.asarray(cloud.x) - x) * 8).astype(int)
    j = 399 - np.floor((np.asarray(cloud.y) - y) * 8).astype(int)
    order = np.argsort(cloud.Z, kind="stable")
    pixels = np.full((400, 1216, 3), 255, dtype=np.uint8)
    for offset, labels in [(0, source), (408, target)]:
        pixels[j[order], i[order] + offset] = palette[labels[order]]
    diff = source != target
    pixels[j, i + 816] = [208, 214, 220]
    pixels[j[diff], i[diff] + 816] = [173, 28, 84]
    meta = PngImagePlugin.PngInfo()
    meta.add_text("CRS", "EPSG:2177 / PL-EVRF2007-NH")
    meta.add_text("Origin", f"{x} {y}")
    Image.fromarray(pixels).save(path, pnginfo=meta)


def table(title: str, rows: str, columns: str, stats: dict[str, Any]) -> list[str]:
    def pct(v: float | None) -> str:
        return "—" if v is None else f"{v:.2%}"

    k = stats["kappa"]
    lines = [
        f"## {title}",
        "",
        f"Rows show {rows}. Columns show {columns}. "
        "IoU measures class agreement. A dash means that neither pass used the class.",
        "",
        f"Overall agreement {pct(stats['accuracy'])}. "
        + ("Cohen’s kappa is undefined." if k is None else f"Cohen’s kappa {k:.4f}."),
        "",
        "| Class | " + " | ".join(NAMES) + " | IoU |",
        "|---|" + "---:|" * (len(NAMES) + 1),
    ]
    for name, row, value in zip(NAMES, stats["matrix"], stats["iou"], strict=True):
        lines.append(f"| {name} | " + " | ".join(f"{n:,}" for n in row) + f" | {pct(value)} |")
    return lines + [""]


def main() -> None:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    required = [OUTPUT / f"{s}.laz" for s in config["tiles"]]
    required.extend(OUTPUT / "repeat" / f"{s}.laz" for s in config["repeat"])
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise SystemExit("Human labels missing: " + ", ".join(missing))
    log_access("step 7 verify original hashes", "annotation exports")
    verify_originals(config, INPUT)
    DEST.mkdir(parents=True, exist_ok=True)
    total = np.zeros((len(NAMES), len(NAMES)), dtype=np.int64)
    repeated = np.zeros_like(total)
    lookup = mapping()
    images = []
    for stem, (x, y) in config["tiles"].items():
        log_access("step 7 label audit", stem)
        name = stem + ".laz"
        cloud = laspy.read(INPUT / name)
        initial, edited = compare(cloud, laspy.read(OUTPUT / name))
        source, target = lookup[initial], lookup[edited]
        total += confusion(target, source)
        views(cloud, source, target, x, y, DEST / f"{stem}.png")
        images.append(f"![{stem}](../results/quality/{stem}.png)")
        if stem in config["repeat"]:
            _, second = compare(cloud, laspy.read(OUTPUT / "repeat" / name))
            repeated += confusion(target, lookup[second])
            views(cloud, target, lookup[second], x, y, DEST / f"{stem}-repeat.png")
            images.append(f"![{stem} repeat](../results/quality/{stem}-repeat.png)")
    stats: dict[str, Any] = dict(
        official=scores(total),
        repeat=scores(repeated),
        config=CONFIG.as_posix(),
        seed=None,
        date=datetime.now().astimezone().isoformat(),
        hardware=platform.processor(),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    (DEST / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Annotation quality",
        "",
        "Eight purposefully selected test cores represent difficult cases. These scores do "
        "not estimate citywide accuracy. The two repeat cores measure the same annotator twice.",
        "",
        *table("Official labels", "first human pass", "mapped official classes", stats["official"]),
        *table("Repeat labels", "first human pass", "second human pass", stats["repeat"]),
        "## Review views",
        "",
        "Left and centre show the original and revised classes. For repeat images they show "
        "the two human passes. Magenta on the right marks any changed return. The class panels "
        "show the top return only. GUGiK, EPSG:2177, PL-EVRF2007-NH.",
        "",
        *images,
    ]
    Path("docs/label-quality.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
