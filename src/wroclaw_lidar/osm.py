"""Assemble building ways and multipolygons from the Geofabrik OSM extract."""

import hashlib
import json
import platform
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import geopandas as gpd
import osmium
import shapely
import yaml

CONFIG = Path("config/osm.yaml")
OUT = Path("results/buildings_osm.gpkg")


class Buildings(osmium.SimpleHandler):
    def __init__(self, region: Any) -> None:
        super().__init__()
        self.make = osmium.geom.WKBFactory()
        self.region = region
        shapely.prepare(self.region)
        self.records: list[dict[str, Any]] = []
        self.invalid = 0

    def area(self, obj: Any) -> None:
        kind = obj.tags.get("building")
        if not kind or kind == "no":
            return
        try:
            geom = shapely.from_wkb(self.make.create_multipolygon(obj))
        except (RuntimeError, shapely.errors.GEOSException):
            self.invalid += 1
            return
        if not self.region.intersects(geom):
            return
        if not geom.is_valid:
            geom = shapely.make_valid(geom)
        if geom.is_empty or geom.area == 0:
            self.invalid += 1
            return
        self.records.append(
            dict(
                osm_type="way" if obj.from_way() else "relation",
                osm_id=obj.orig_id(),
                building=kind,
                geometry=geom,
            )
        )


def extract(raw: bytes, fmt: str, study: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, int]:
    # The envelope is just a coarse filter. Intersect precisely in the native survey CRS.
    region = shapely.box(*study.to_crs(4326).total_bounds).buffer(0.001)
    handler = Buildings(region)
    handler.apply_buffer(raw, fmt, locations=True, idx="flex_mem")
    if not handler.records:
        raise ValueError("No matching OSM buildings")
    buildings = gpd.GeoDataFrame(handler.records, crs=4326).to_crs(study.crs)
    clipped = gpd.overlay(buildings, study, how="intersection", keep_geom_type=True)
    clipped = clipped[clipped.geometry.area > 0].copy()
    clipped["area_m2"] = clipped.geometry.area
    return clipped, handler.invalid


def main() -> None:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    rows = json.loads(Path("results/inspection/survey.json").read_text(encoding="utf-8"))["sheets"]
    study = gpd.GeoDataFrame(
        [
            dict(
                sheet=r["sheet"],
                district=r["district"],
                lidar_date=r["survey"],
                geometry=shapely.box(*r["bbox"]),
            )
            for r in rows
        ],
        crs=config["target_crs"],
    )
    print("Reading the dated Dolnośląskie extract into memory.", flush=True)
    with urlopen(config["source"], timeout=120) as response:
        raw = response.read(config["bytes"] + 1)
    if len(raw) != config["bytes"]:
        raise ValueError("Unexpected extract length")
    digest = hashlib.sha256(raw).hexdigest()
    if "sha256" in config and digest != config["sha256"]:
        raise ValueError("Unexpected OSM checksum")
    with osmium.io.Reader(osmium.io.FileBuffer(raw, "pbf")) as reader:
        date = reader.header().get("osmosis_replication_timestamp")
    if not date:
        raise ValueError("Extract date missing")
    print(date, digest, flush=True)
    clipped, invalid = extract(raw, "pbf", study)
    clipped["osm_date"] = date
    # Merge fragments of the same building across adjacent sheets within a district.
    group = ["district", "osm_type", "osm_id", "building", "lidar_date", "osm_date"]
    merged = clipped.dissolve(
        by=group, as_index=False, aggfunc={"sheet": lambda s: ",".join(sorted(s))}
    )
    merged["area_m2"] = merged.geometry.area
    if merged.empty or not merged.is_valid.all():
        raise ValueError("Missing or invalid footprints")
    counts = Counter(merged.district)
    if set(counts) != set(study.district):
        raise ValueError("OSM district missing")
    credits = {
        "attribution": config["attribution"],
        "licence": config["licence"],
        "copyright": "https://www.openstreetmap.org/copyright",
        "source": config["source"],
    }
    temp = OUT.with_name("osm-next.gpkg")
    merged.to_file(temp, driver="GPKG", layer="buildings", index=False, metadata=credits)
    check = gpd.read_file(temp, layer="buildings")
    if len(check) != len(merged) or check.crs.to_epsg() != 2177:
        raise ValueError("GeoPackage read-back failed")
    temp.replace(OUT)
    stats = dict(
        date=datetime.now().astimezone().isoformat(),
        config=CONFIG.as_posix(),
        seed=None,
        hardware=platform.processor(),
        crs=config["target_crs"],
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        sha256=digest,
        osm_date=date,
        source=credits,
        invalid_regional_geometries=invalid,
        unique_features=len(merged.drop_duplicates(["osm_type", "osm_id"])),
        by_district=dict(counts),
        sheets=[dict(id=r["sheet"], lidar_date=r["survey"], osm_date=date) for r in rows],
    )
    Path("results/osm.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(counts)


if __name__ == "__main__":
    main()
