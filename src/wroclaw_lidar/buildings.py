"""Polygonize model-labelled roof returns in the native survey coordinate system."""

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import geopandas as gpd
import laspy
import numpy as np
import rasterio.features
import yaml
from PIL import Image, PngImagePlugin
from rasterio.transform import from_origin
from scipy import ndimage
from shapely.geometry import shape

from .classes import NAMES
from .prepare import Array

CONFIG = Path("config/footprints.yaml")
CLASSIFIED = Path("data/classified")
OUT = Path("results/buildings_lidar.gpkg")


def predicted(paths: list[Path], cfg: dict[str, Any]) -> Iterator[tuple[Array, ...]]:
    for path in paths:
        with laspy.open(path) as reader:
            header = reader.header
            dims = set(header.point_format.dimension_names)
            if not {"PredictedClass", "Confidence", "HeightAboveGround"} <= dims:
                raise ValueError(f"{path} lacks model predictions")
            if header.parse_crs(prefer_wkt=False).to_string() != cfg["crs"]:
                raise ValueError("Unexpected classified CRS")
            for p in reader.chunk_iterator(500000):
                select = (p.PredictedClass == NAMES.index("building")) & (
                    p.HeightAboveGround >= cfg["height_min_m"]
                )
                if select.any():
                    yield tuple(
                        np.asarray(a)[select] for a in (p.x, p.y, p.HeightAboveGround, p.Confidence)
                    )


def polygonize(
    chunks: Iterable[tuple[Array, ...]],
    bounds: tuple[float, float, float, float],
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], Array]:
    left, bottom, right, top = bounds
    cell = cfg["cell_m"]
    width, height = round((right - left) / cell), round((top - bottom) / cell)
    mask = np.zeros((height, width), dtype=bool)
    samples = []
    for x, y, z, confidence in chunks:
        col = np.floor((x - left) / cell).astype(np.int32)
        row = height - 1 - np.floor((y - bottom) / cell).astype(np.int32)
        if ((col < 0) | (col >= width) | (row < 0) | (row >= height)).any():
            raise ValueError("Return outside declared bounds")
        if not np.all(
            np.isfinite(confidence) & (confidence >= 0) & (confidence <= 1) & np.isfinite(z)
        ):
            raise ValueError("Invalid prediction")
        mask[row, col] = True
        samples.append((row * width + col, z.astype(np.float32), confidence.astype(np.float32)))
    kernel = np.ones((3, 3), dtype=bool)
    filled = ndimage.binary_closing(np.pad(mask, 2), kernel, iterations=cfg["closing_iterations"])
    cleaned = ndimage.binary_opening(filled, kernel, iterations=cfg["opening_iterations"])[
        2:-2, 2:-2
    ]
    labels, num = ndimage.label(cleaned)
    if not num:
        return [], cleaned
    sizes = np.bincount(labels.ravel())
    valid = sizes * cell**2 >= cfg["area_min_m2"]
    valid[0] = False
    keep = valid[labels]
    pixel, hag, conf = [np.concatenate(values) for values in zip(*samples, strict=True)]
    del samples
    ids = labels.ravel()[pixel]
    order = np.argsort(ids, kind="stable")
    offsets = np.cumsum(np.bincount(ids, minlength=num + 1))
    transform = from_origin(left, top, cell, cell)
    features = []
    for raw, value in rasterio.features.shapes(labels, mask=keep, transform=transform):
        key = int(value)
        polygon = shape(raw).simplify(cfg["simplify_m"], preserve_topology=True)
        if polygon.area < cfg["area_min_m2"]:
            keep[labels == key] = False
            continue
        take = order[offsets[key - 1] : offsets[key]]
        if not len(take):
            raise ValueError("Synthetic component without source points")
        features.append(
            dict(
                geometry=polygon,
                area_m2=polygon.area,
                roof_med_m=float(np.median(hag[take])),
                roof_max_m=float(hag[take].max()),
                point_count=len(take),
                confidence=float(conf[take].mean(dtype=np.float64)),
            )
        )
    return features, keep


def main() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    rows = json.loads(Path("results/inspection/survey.json").read_text(encoding="utf-8"))["sheets"]
    paths = {r["sheet"]: CLASSIFIED / (r["sheet"] + ".laz") for r in rows}
    missing = [key for key, path in paths.items() if not path.is_file()]
    if missing:
        raise SystemExit(f"Need model-classified LAZ for {len(missing)} sheets under {CLASSIFIED}")
    results = []
    for n, name in enumerate(dict.fromkeys(r["district"] for r in rows)):
        group = [r for r in rows if r["district"] == name]
        boxes = np.array([r["bbox"] for r in group])
        bounds = (boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max())
        chunks = predicted([paths[r["sheet"]] for r in group], config)
        features, mask = polygonize(chunks, bounds, config)
        if not features:
            raise ValueError(f"Empty footprint layer: {name}")
        for f in features:
            results.append(dict(**f, district=name, vertical=config["vertical"]))
        if n < 3:
            info = PngImagePlugin.PngInfo()
            info.add_text("CRS", config["crs"])
            info.add_text("district", name)
            Image.fromarray(mask).save(f"results/footprints-{n + 1}.png", pnginfo=info)
    frame = gpd.GeoDataFrame(results, crs=config["crs"])
    frame["lidar_id"] = np.arange(len(frame))
    frame.to_file(OUT, layer="buildings", driver="GPKG", index=False)


if __name__ == "__main__":
    main()
