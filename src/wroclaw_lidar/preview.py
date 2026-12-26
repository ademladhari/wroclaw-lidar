"""Make an offline reference atlas with survey imagery and real OSM polygons."""

import base64
import json
from pathlib import Path
from typing import Any

import geopandas as gpd
from PIL import Image

from .inspect import NAMES, OUT
from .osm import OUT as BUILDINGS


def encoded(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def rings(geometry: Any) -> list[list[list[float]]]:
    polygons = [geometry] if geometry.geom_type == "Polygon" else geometry.geoms
    return [
        [[round(x, 2), round(y, 2)] for x, y in ring.coords]
        for polygon in polygons
        for ring in [polygon.exterior, *polygon.interiors]
    ]


def main() -> None:
    rows = json.loads((OUT / "survey.json").read_text(encoding="utf-8"))["sheets"]
    osm = gpd.read_file(BUILDINGS)
    if osm.crs.to_epsg() != 2177:
        raise ValueError("Unexpected projection")
    data = []
    for name, slug in zip(dict.fromkeys(r["district"] for r in rows), NAMES, strict=True):
        sheets = [r for r in rows if r["district"] == name]
        subset = osm[osm.district == name]
        classes = OUT / f"{slug}-classes.png"
        with Image.open(classes) as img:
            x, _, _, y, _, _ = map(int, img.info["GeoTransform"].split())
        features = [
            dict(
                id=f"{r.osm_type}/{r.osm_id}",
                kind=r.building,
                area=round(r.area_m2, 1),
                rings=rings(r.geometry),
                box=r.geometry.bounds,
            )
            for r in subset.itertuples()
        ]
        data.append(
            dict(
                name=name,
                x=x,
                y=y,
                classes=encoded(classes),
                shade=encoded(OUT / f"{slug}-surface.png"),
                sheets=[s["bbox"] for s in sheets],
                points=sum(s["points"] for s in sheets),
                buildings=features,
            )
        )
    script = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    html = Path("web/index.html").read_text(encoding="utf-8")
    page = html.replace("/*SURVEY_DATA*/[]", script)
    path = Path("web/atlas.html")
    path.write_text(page, encoding="utf-8")
    print(f"{len(data)} districts, {len(osm)} polygons, {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
