"""Geometry-only SMRF baseline. Fit thresholds on validation cores only."""

import argparse
import faulthandler
import hashlib
import json
import platform
import subprocess
import sys
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import laspy
import numpy as np
import pdal
import yaml

from . import annotation
from .classes import NAMES, mapping
from .download import MANIFEST, load
from .prepare import Array
from .quality import confusion, scores
from .tiles import iter_chunks, metadata

CONFIG = Path("config/baseline.yaml")
VALIDATION = Path("results/baseline-validation.json")
GEOMETRY = np.dtype(
    [("X", "f8"), ("Y", "f8"), ("Z", "f8"), ("ReturnNumber", "u1"), ("NumberOfReturns", "u1")]
)


def fingerprint() -> str:
    digest = hashlib.sha256()
    for path in (
        CONFIG,
        Path(__file__),
        Path("results/preparation.json"),
        Path("config/classes.yaml"),
        Path("pixi.lock"),
    ):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def geometry(points: Any) -> Array:
    xyz = np.empty(len(points), dtype=GEOMETRY)
    xyz["X"], xyz["Y"], xyz["Z"] = points.x, points.y, points.z
    xyz["ReturnNumber"] = points.return_number
    xyz["NumberOfReturns"] = points.number_of_returns
    return xyz


def features(xyz: Array, config: dict[str, Any]) -> Array:
    if xyz.dtype != GEOMETRY:
        raise ValueError("Only coordinates and return numbers allowed")
    stages = [
        {"type": "filters.smrf", "window": config["window"]},
        {"type": "filters.hag_nn", "count": config["height_neighbours"]},
        {
            "type": "filters.covariancefeatures",
            "mode": "normalized",
            "feature_set": "Planarity,Scattering,Verticality",
            "knn": config["neighbours"],
            "threads": config["threads"],
        },
    ]
    pipe = pdal.Pipeline(json.dumps(stages), arrays=[xyz])
    if pipe.execute() != len(xyz):
        raise ValueError("PDAL changed point count")
    result: Array = pipe.arrays[0]
    for axis in "XYZ":
        if not np.array_equal(result[axis], xyz[axis]):
            raise ValueError("PDAL changed point order")
    return result


def relief(data: Array) -> Array:
    # Within-cell vertical range is robust to a single isolated flat return.
    i = np.floor((data["X"] - data["X"].min()) / 2).astype(int)
    j = np.floor((data["Y"] - data["Y"].min()) / 2).astype(int)
    cell = j * (i.max() + 1) + i
    low = np.full(cell.max() + 1, np.inf)
    high = np.full_like(low, -np.inf)
    np.minimum.at(low, cell, data["Z"])
    np.maximum.at(high, cell, data["Z"])
    return np.where(np.bincount(cell)[cell] >= 8, (high - low)[cell], np.inf)


def classify(data: Array, span: Array, t: dict[str, float]) -> Array:
    h = data["HeightAboveGround"]
    planar = (data["Planarity"] >= t["planarity"]) & (data["Scattering"] <= t["scattering"])
    roof = (h >= t["roof_height"]) & planar & (data["Verticality"] <= t["verticality"])
    leaves = ((h > 0.15) & (data["Scattering"] > t["scattering"])) | (
        (data["NumberOfReturns"] > 1) & (data["ReturnNumber"] < data["NumberOfReturns"])
    )
    ground = (data["Classification"] == 2) & (h < 0.4)
    water = (span < t["flatness"]) & (data["Verticality"] < 0.012) & (h < 0.25)
    prediction = np.zeros(len(data), dtype=np.uint8)
    prediction[ground] = 1
    prediction[leaves] = 2
    prediction[roof] = 3
    prediction[water] = 4
    return prediction


def validation_tiles(source: str) -> Iterator[tuple[str, Array, Array, Array]]:
    # Group once per source. Never feed source class or official HAG into PDAL.
    lookup = mapping()
    for sheet in load(MANIFEST):
        if sheet.sheet_id != source:
            continue
        with np.load(metadata(sheet)) as index:
            origins = index["origins"]
            ids = np.flatnonzero(index["split"] == 1)
            hist = index["histogram"]
        if not len(ids):
            continue
        print(sheet.sheet_id, len(ids), flush=True)
        buckets: dict[int, list[tuple[Array, Array]]] = {int(k): [] for k in ids}
        for p, _, tiles in iter_chunks(sheet, {"validation"}):
            codes = lookup[np.asarray(p.classification)]
            coords = geometry(p)
            for k in np.unique(tiles):
                pick = tiles == k
                buckets[int(k)].append((coords[pick], codes[pick]))
        for k in ids:
            x, y = origins[k]
            if not hist[k].sum():
                continue
            values, targets = zip(*buckets[int(k)], strict=True)
            xyz = np.concatenate(values)
            truth = np.concatenate(targets)
            if len(xyz) != hist[k].sum():
                raise ValueError("Core point count mismatch")
            nearby = [xyz]
            for other in ids:
                u, v = origins[other]
                if k == other or max(abs(x - u), abs(y - v)) > 50:
                    continue
                for chunk, _ in buckets[int(other)]:
                    inside = (
                        (chunk["X"] >= x - 3)
                        & (chunk["X"] < x + 53)
                        & (chunk["Y"] >= y - 3)
                        & (chunk["Y"] < y + 53)
                    )
                    if inside.any():
                        nearby.append(chunk[inside])
            yield f"{x}-{y}", np.concatenate(nearby), truth, origins[k]
        del buckets


def evaluate(
    tiles: Iterator[tuple[str, Array, Array, Array]], config: dict[str, Any]
) -> dict[str, Any]:
    start = time.perf_counter()
    candidates = config["candidates"]
    matrices = np.zeros((len(candidates), 5, 5), dtype=np.int64)
    count = 0
    for name, xyz, truth, _ in tiles:
        print(name, flush=True)
        try:
            data = features(xyz, config)
            heights = relief(data)
            for matrix, t in zip(matrices, candidates, strict=True):
                predicted = classify(data, heights, t)[: len(truth)]
                matrix += confusion(truth, predicted)
        except Exception as error:
            raise RuntimeError(f"Geometry failure in {name}") from error
        count += 1
        if not count % 25:
            print(f"{count} cores", flush=True)
    return aggregate(matrices, candidates, count, time.perf_counter() - start)


def aggregate(
    matrices: Array, candidates: list[dict[str, float]], count: int, elapsed: float
) -> dict[str, Any]:
    results = []
    for matrix, t in zip(matrices, candidates, strict=True):
        values = scores(matrix)
        values["miou"] = float(np.mean([v for v in values["iou"] if v is not None]))
        results.append(dict(thresholds=t, **values))
    return dict(
        date=datetime.now().astimezone().isoformat(),
        config=CONFIG.as_posix(),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        hardware=platform.processor(),
        fingerprint=fingerprint(),
        seed=None,
        classes=NAMES,
        crs="EPSG:2177",
        cores=count,
        points=int(matrices[0].sum()),
        wall_seconds=elapsed,
        seconds_per_nominal_km2=elapsed / (count * 0.0025),
        candidates=results,
        best=int(np.argmax([r["miou"] for r in results])),
    )


def corrected_tiles(cfg: dict[str, Any]) -> Iterator[tuple[str, Array, Array, Array]]:
    for stem, origin in cfg["tiles"].items():
        annotation.log_access("step 8 corrected baseline", stem)
        before = laspy.read(annotation.INPUT / f"{stem}.laz")
        after = laspy.read(annotation.OUTPUT / f"{stem}.laz")
        _, truth = annotation.compare(before, after)
        yield stem, geometry(before.points), mapping()[truth], np.asarray(origin)


def main() -> None:
    faulthandler.enable()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corrected", action="store_true")
    parser.add_argument("--sheet", help=argparse.SUPPRESS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cache = Path("data/baseline")
    cache.mkdir(parents=True, exist_ok=True)
    if args.sheet:
        if args.sheet not in {s.sheet_id for s in load(MANIFEST)}:
            raise ValueError("Invalid sheet")
        result = evaluate(validation_tiles(args.sheet), cfg)
        (cache / f"{args.sheet}.json").write_text(json.dumps(result), encoding="utf-8")
    elif not args.corrected:
        matrices = np.zeros((len(cfg["candidates"]), 5, 5), dtype=np.int64)
        count = 0
        seconds = 0.0
        for sheet in load(MANIFEST):
            with np.load(metadata(sheet)) as data:
                if 1 not in data["split"]:
                    continue
            path = cache / f"{sheet.sheet_id}.json"
            if not (
                args.resume
                and path.exists()
                and json.loads(path.read_text()).get("fingerprint") == fingerprint()
            ):
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "wroclaw_lidar.baseline",
                        "--sheet",
                        sheet.sheet_id,
                    ],
                    check=True,
                )
            part = json.loads(path.read_text())
            if [r["thresholds"] for r in part["candidates"]] != cfg["candidates"]:
                raise ValueError("Stale baseline cache")
            matrices += np.asarray([r["matrix"] for r in part["candidates"]])
            count += part["cores"]
            seconds += part["wall_seconds"]
        result = aggregate(matrices, cfg["candidates"], count, seconds)
        expected = sum(json.loads(Path("results/classes.json").read_text())["counts"]["validation"])
        if result["points"] != expected:
            raise ValueError("Not all validation points scored")
        VALIDATION.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        labels = yaml.safe_load(annotation.CONFIG.read_text(encoding="utf-8"))
        annotation.check(labels, False)
        validation = json.loads(VALIDATION.read_text())
        selected = validation["candidates"][validation["best"]]
        cfg["candidates"] = [selected["thresholds"]]
        scored = evaluate(corrected_tiles(labels), cfg)
        Path("results/baseline.json").write_text(
            json.dumps(dict(validation=validation, corrected=scored), indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
