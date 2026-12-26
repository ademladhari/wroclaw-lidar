"""Export held-out annotation cores and check manually corrected files."""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import laspy
import numpy as np
import yaml
from pyproj import CRS

from .classes import LAS, mapping
from .tiles import read_tile

CONFIG = Path("config/annotation.yaml")
INPUT = Path("data/annotation")
OUTPUT = Path("labels")
ACCESS = Path("data/test-access.jsonl")


def log_access(action: str, tile: str) -> None:
    ACCESS.parent.mkdir(parents=True, exist_ok=True)
    with ACCESS.open("a", encoding="utf-8") as file:
        record = {"at": datetime.now().astimezone().isoformat(), "purpose": action, "tile": tile}
        file.write(json.dumps(record) + "\n")


def export(config: dict[str, Any]) -> None:
    INPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "repeat").mkdir(parents=True, exist_ok=True)
    summaries = []
    for stem, (x, y) in config["tiles"].items():
        path = INPUT / f"{stem}.laz"
        if path.exists():
            raise FileExistsError(f"Protecting existing originals in {INPUT}. Check {path}.")
        log_access("step 6 prefill", stem)
        points, _, core = read_tile(x, y, "test")
        if not core.all():
            raise ValueError("Annotation must contain only core returns")
        header = laspy.LasHeader(point_format=3, version="1.2")
        header.add_crs(CRS.from_user_input(config["crs"]))
        header.global_encoding.gps_time_type = 1
        header.scales = points.scales
        header.offsets = points.offsets
        header.system_identifier = "GUGiK / PL-EVRF2007-NH"
        cloud = laspy.LasData(header, points)
        cloud.classification = LAS[mapping()[np.asarray(points.classification)]]
        cloud.write(path)
        written = laspy.read(path)
        if not np.array_equal(written.points.array, cloud.points.array):
            raise ValueError("LAZ round trip changed source records")
        summaries.append(
            dict(
                tile=stem,
                xy=[x, y],
                points=len(core),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
        print(stem, len(core), flush=True)
    result = {"crs": config["crs"], "vertical": config["vertical"], "tiles": summaries}
    (INPUT / "manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def compare(before: Any, after: Any) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Match records by original attributes, even if the editor changed row order."""
    if len(before.points) != len(after.points):
        raise ValueError("Point count changed")
    if (
        before.points.array.dtype != after.points.array.dtype
        or not after.header.are_points_compressed
    ):
        raise ValueError("Save as compressed LAZ in the original point format")
    crs = after.header.parse_crs(prefer_wkt=False)
    if crs is None or crs.to_epsg() != before.header.parse_crs(prefer_wkt=False).to_epsg():
        raise ValueError("Coordinate reference changed")
    if not np.isin(after.classification, LAS).all():
        raise ValueError(f"Only the project LAS codes are valid: {LAS}")

    def ordered(cloud: Any) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        a = cloud.points.array.copy()
        for axis in "XYZ":
            scaled = np.asarray(cloud[axis.lower()]) - before.header.offsets["XYZ".index(axis)]
            raw = scaled / before.header.scales["XYZ".index(axis)]
            if not np.allclose(raw, np.rint(raw), rtol=0, atol=1e-5):
                raise ValueError("Coordinates off the original grid")
            a[axis] = np.rint(raw)
        a["raw_classification"] &= 224
        key = a.view(f"V{a.dtype.itemsize}").ravel()
        order = np.argsort(key, kind="stable")
        return key[order], order

    source, original = ordered(before)
    target, corrected = ordered(after)
    if not np.array_equal(source, target):
        raise ValueError("Coordinates or non-classification attributes changed")
    labels = np.empty(len(original), dtype=np.uint8)
    labels[original] = np.asarray(after.classification)[corrected]
    return np.asarray(before.classification), labels


def verify_originals(config: dict[str, Any], folder: Path) -> None:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    tiles = {item["tile"]: item for item in manifest["tiles"]}
    if {key: value["xy"] for key, value in tiles.items()} != config["tiles"]:
        raise ValueError("Annotation tile origins differ from the export")
    for stem, row in tiles.items():
        with (folder / f"{stem}.laz").open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                raise ValueError(f"Annotation original changed: {stem}")


def check(config: dict[str, Any], repeat: bool) -> None:
    folder = OUTPUT / "repeat" if repeat else OUTPUT
    names = config["repeat"] if repeat else config["tiles"]
    if any((folder / f"{stem}.laz").exists() for stem in names):
        log_access("step 6 verify original hashes", "annotation exports")
        verify_originals(config, INPUT)
    missing = []
    for stem in names:
        path = folder / f"{stem}.laz"
        if not path.exists():
            missing.append(stem)
            continue
        log_access("step 6 format check", stem)
        before, after = compare(laspy.read(INPUT / path.name), laspy.read(path))
        changed = int((before != after).sum())
        if not changed:
            print(f"{stem} unchanged. Confirm manual review in labels/notes.md.")
        print(f"{stem}: {len(after):,} points, {changed:,} labels changed")
    if missing:
        raise SystemExit(f"Awaiting human corrections in {folder}: " + ", ".join(missing))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "check", "repeat"])
    args = parser.parse_args()
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if args.action == "export":
        export(config)
    else:
        check(config, args.action == "repeat")


if __name__ == "__main__":
    main()
