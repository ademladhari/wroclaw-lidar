"""Spatial agreement between independently extracted roofs and OSM footprints."""

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio.features
import shapely
from rasterio.transform import from_origin

from .buildings import OUT as LIDAR
from .osm import OUT as OSM

RESOLUTION = 0.5
THRESHOLD = 0.5


def area_counts(predicted: list[Any], reference: list[Any]) -> tuple[int, int]:
    if not predicted and not reference:
        return 0, 0
    bounds = shapely.total_bounds(predicted + reference)
    lft, bot = np.floor(bounds[:2] / RESOLUTION) * RESOLUTION
    right, top = np.ceil(bounds[2:] / RESOLUTION) * RESOLUTION
    dims = (round((top - bot) / RESOLUTION), round((right - lft) / RESOLUTION))
    transform = from_origin(lft, top, RESOLUTION, RESOLUTION)

    def burn(features: list[Any]) -> Any:
        if not features:
            return np.zeros(dims, dtype=np.uint8)
        return rasterio.features.rasterize(
            features, out_shape=dims, transform=transform, dtype="uint8"
        )

    a, b = burn(predicted), burn(reference)
    return int(np.count_nonzero(a & b)), int(np.count_nonzero(a | b))


def blocks(geometries: list[Any]) -> list[Any]:
    # Polygon union keeps corner-only contacts as separate polygons.
    return list(shapely.get_parts(shapely.union_all(geometries)))


def match(
    predicted: list[Any], reference: list[Any]
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    index = shapely.STRtree(reference)
    candidates = []
    cross: dict[int, int] = {}
    for i, roof in enumerate(predicted):
        for j in index.query(roof, predicate="intersects"):
            other = reference[j]
            overlap = roof.intersection(other).area
            if overlap <= 0:
                continue
            score = overlap / (roof.area + other.area - overlap)
            candidates.append((-score, i, int(j)))
            if overlap >= 0.5 * other.area:
                cross[i] = cross.get(i, 0) + 1
    best_pred: dict[int, tuple[int, float]] = {}
    best_ref: dict[int, tuple[int, float]] = {}
    pairs: dict[int, int] = {}
    taken = set()
    for negative, i, j in sorted(candidates):
        best_pred.setdefault(i, (j, -negative))
        best_ref.setdefault(j, (i, -negative))
        if -negative >= THRESHOLD and i not in pairs and j not in taken:
            pairs[i] = j
            taken.add(j)
    rows = []
    for i, geom in enumerate(predicted):
        j, score = best_pred.get(i, (-1, 0.0))
        if cross.get(i, 0) > 1:
            flag = "possible merge"
        elif j < 0:
            flag = "no OSM overlap"
        elif i in pairs:
            flag = "match"
        elif geom.hausdorff_distance(reference[j]) <= 1:
            flag = "possible eaves"
        else:
            flag = "review"
        rows.append(
            dict(
                geometry=geom,
                side="lidar",
                source=i,
                partner=pairs.get(i, -1),
                nearest=j,
                best_iou=score,
                reason=flag,
            )
        )
    for j, geom in enumerate(reference):
        if j in taken:
            continue
        i, score = best_ref.get(j, (-1, 0.0))
        rows.append(
            dict(
                geometry=geom,
                side="osm",
                source=j,
                partner=-1,
                nearest=i,
                best_iou=score,
                reason="no roof overlap" if i < 0 else "review",
            )
        )
    return dict(predicted=len(predicted), reference=len(reference), matched=len(pairs)), rows


def metrics(counts: dict[str, int]) -> dict[str, float | None]:
    p, r, m = counts["predicted"], counts["reference"], counts["matched"]
    return dict(
        precision=m / p if p else None,
        recall=m / r if r else None,
        f1=2 * m / (p + r) if p + r else None,
    )


def main() -> None:
    if not LIDAR.is_file() or not OSM.is_file():
        raise SystemExit("Both the model-derived building layer and OSM reference are required.")
    roofs, osm = gpd.read_file(LIDAR), gpd.read_file(OSM)
    if roofs.crs != osm.crs or roofs.crs.to_epsg() != 2177:
        raise ValueError("Both inputs must be in EPSG:2177")
    all_rows = []
    summaries: dict[str, dict[str, Any]] = {}
    for district in sorted(set(roofs.district) | set(osm.district)):
        a = roofs[roofs.district == district].reset_index(drop=True)
        b = osm[osm.district == district].reset_index(drop=True)
        pred, ref = list(a.geometry), list(b.geometry)
        both, either = area_counts(pred, ref)
        counts, rows = match(pred, ref)
        merged, _ = match(pred, blocks(ref))
        for row in rows:
            i, j = row["source"], row["nearest"]
            if row["side"] == "osm":
                i, j = j, i
            row.update(
                district=district,
                lidar_id=int(a.lidar_id[i]) if i >= 0 else None,
                osm_key=f"{b.osm_type[j]}/{b.osm_id[j]}" if j >= 0 else None,
            )
        all_rows.extend(rows)
        summaries[district] = dict(
            intersection=both, union=either, individual=counts, merged=merged
        )
    summaries["overall"] = {
        key: sum(v[key] for v in summaries.values()) for key in ["intersection", "union"]
    }
    for kind in ("individual", "merged"):
        summaries["overall"][kind] = {
            key: sum(v[kind][key] for d, v in summaries.items() if d != "overall")
            for key in ("predicted", "reference", "matched")
        }
    for row in summaries.values():
        row["area_iou"] = row["intersection"] / row["union"] if row["union"] else None
        for kind in ("individual", "merged"):
            row[kind].update(metrics(row[kind]))
    frame = gpd.GeoDataFrame(all_rows, crs=roofs.crs)
    frame.to_file(
        "results/comparison.gpkg",
        layer="comparison",
        index=False,
        metadata={"attribution": "© OpenStreetMap contributors", "licence": "ODbL 1.0"},
    )
    Path("results/compare.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
