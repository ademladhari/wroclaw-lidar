"""Build the static map with a separate reference-only mode for development."""

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import geopandas as gpd
from PIL import Image, PngImagePlugin
from pyproj import Transformer

from .inspect import NAMES, OUT

SITE = Path("web/site")
WORK = Path("data/web")
MODULES = Path(".tools/web/node_modules")
IMAGE = "wroclaw-tippecanoe:2.79.0"


def layers(reference: bool) -> dict[str, Any]:
    osm = gpd.read_file("results/buildings_osm.gpkg")
    data = {"osm": osm}
    if not reference:
        lidar = gpd.read_file("results/buildings_lidar.gpkg")
        pairs = gpd.read_file("results/comparison.gpkg")
        heights = lidar[["lidar_id", "roof_med_m", "roof_max_m", "confidence"]]
        data.update(
            lidar=lidar,
            comparison=pairs.merge(heights, on="lidar_id", how="left", validate="many_to_one"),
        )
    for name, frame in data.items():
        if frame.crs.to_epsg() != 2177 or not len(frame) or not frame.is_valid.all():
            raise ValueError(f"Bad input layer {name}")
        frame.to_crs(4326).to_file(WORK / f"{name}.geojson", driver="GeoJSON", index=False)
    return data


def package(names: list[str]) -> Path:
    options = [
        "-q",
        "--force",
        "-Z13",
        "-z17",
        "--no-tile-size-limit",
        "--no-feature-limit",
        "-A",
        "GUGiK / © OpenStreetMap contributors / ODbL 1.0",
    ]
    for name in names:
        options.extend(["-L", f"{name}:{name}.geojson"])
    path = WORK / "survey.pmtiles"
    options.extend(["-o", path.name])
    if shutil.which("tippecanoe"):
        subprocess.run(["tippecanoe", *options], cwd=WORK, check=True)
    else:
        subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--network",
                "none",
                "--cpus",
                "3",
                "--mount",
                f"type=bind,source={WORK.resolve()},target=/data",
                "-w",
                "/data",
                IMAGE,
                "tippecanoe",
                *options,
            ],
            check=True,
        )
    with path.open("rb") as stream:
        if stream.read(8) != b"PMTiles\x03":
            raise ValueError("Expected a version 3 PMTiles archive")
    return path


def districts(reference: bool) -> list[dict[str, Any]]:
    tx = Transformer.from_crs(2177, 4326, always_xy=True)
    sheets = json.loads((OUT / "survey.json").read_text(encoding="utf-8"))["sheets"]
    osm = json.loads(Path("results/osm.json").read_text(encoding="utf-8"))
    scores = (
        {} if reference else json.loads(Path("results/compare.json").read_text(encoding="utf-8"))
    )
    areas = []
    for name, slug in zip(dict.fromkeys(r["district"] for r in sheets), NAMES, strict=True):
        group = [r for r in sheets if r["district"] == name]
        corners = []
        for kind in ["surface", "classes"]:
            source = OUT / f"{slug}-{kind}.png"
            with Image.open(source) as image:
                x, _, _, y, _, _ = map(int, image.info["GeoTransform"].split())
                corners = [
                    tx.transform(x + i, y - j)
                    for i, j in [(0, 0), (image.width, 0), image.size, (0, image.height)]
                ]
                mask = Image.new("L", image.size, 0)
                for sheet in group:
                    left, bottom, right, top = sheet["bbox"]
                    mask.paste(255, (left - x, y - top, right - x, y - bottom))
                rgba = image.convert("RGBA")
                rgba.putalpha(mask)
                meta = PngImagePlugin.PngInfo()
                meta.add_text("CRS", "EPSG:2177")
                meta.add_text("GeoTransform", image.info["GeoTransform"])
                rgba.save(SITE / source.name, pnginfo=meta)
        areas.append(
            dict(
                name=name,
                slug=slug,
                corners=corners,
                osm=int(osm["by_district"][name]),
                survey=sorted({r["survey"] for r in group}),
                points=sum(r["points"] for r in group),
                scores=scores.get(name),
            )
        )
    return areas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    if not args.reference and not Path("results/comparison.gpkg").exists():
        raise SystemExit("Finish the roof comparison or run web-data --reference.")
    if not MODULES.is_dir():
        raise SystemExit("Install MapLibre and PMTiles as described in docs/web.md.")
    SITE.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    data = layers(args.reference)
    archive = package(list(data))
    areas = districts(args.reference)
    shutil.copyfile(archive, SITE / "survey.pmtiles")
    for package_file in [
        "maplibre-gl/dist/maplibre-gl.js",
        "maplibre-gl/dist/maplibre-gl.css",
        "pmtiles/dist/pmtiles.js",
        "maplibre-gl/LICENSE.txt",
    ]:
        shutil.copyfile(MODULES / package_file, SITE / Path(package_file).name)
    shutil.copyfile("web/map.html", SITE / "index.html")
    shutil.copyfile(".tools/web/pmtiles-LICENSE.txt", SITE / "pmtiles-LICENSE.txt")
    shutil.copyfile("results/OSM-LICENCE.md", SITE / "OSM-LICENCE.md")
    config = dict(
        areas=areas,
        reference=args.reference,
        crs="EPSG:4326",
        osmDate=json.loads(Path("results/osm.json").read_text(encoding="utf-8"))["osm_date"],
    )
    (SITE / "areas.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    files = {
        p.relative_to(SITE).as_posix(): p.stat().st_size for p in SITE.rglob("*") if p.is_file()
    }
    if max(files.values()) >= 100_000_000:
        raise ValueError("Web asset exceeds size limit")
    report = dict(
        date=datetime.now().astimezone().isoformat(),
        reference=args.reference,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        config="src/wroclaw_lidar/web_data.py",
        hardware=platform.processor(),
        seed=None,
        features={n: len(f) for n, f in data.items()},
        crs="EPSG:3857 vector tiles",
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        bytes=files,
    )
    name = "web-reference" if args.reference else "web"
    Path(f"results/{name}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{archive.stat().st_size:,} bytes in the vector archive")


if __name__ == "__main__":
    main()
