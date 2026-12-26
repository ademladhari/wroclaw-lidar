"""Spatial agreement between independently extracted roofs and OSM footprints."""

import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio.features
import shapely
from PIL import Image, ImageDraw, PngImagePlugin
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
    pair_scores: dict[int, float] = {}
    taken = set()
    for negative, i, j in sorted(candidates):
        best_pred.setdefault(i, (j, -negative))
        best_ref.setdefault(j, (i, -negative))
        if -negative >= THRESHOLD and i not in pairs and j not in taken:
            pairs[i] = j
            pair_scores[i] = -negative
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
                pair_iou=pair_scores.get(i),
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
                pair_iou=None,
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


def histogram(values: list[float], path: Path) -> None:
    counts, _ = np.histogram(values, bins=np.linspace(0, 1, 11))
    canvas = Image.new("RGB", (820, 370), "#f6f7f2")
    draw = ImageDraw.Draw(canvas)
    draw.text((34, 20), "Best overlap per LiDAR footprint", fill="#142f3a", font_size=22)
    for i, value in enumerate(counts):
        x = 42 + i * 74
        top = 291 - int(value * 202 / max(1, int(counts.max())))
        draw.rectangle((x, top, x + 62, 291), fill="#0b786c" if i >= 5 else "#c25935")
        draw.text((x + 30, top - 16), str(value), fill="#142f3a", anchor="mm", font_size=16)
        draw.text(
            (x + 30, 310), f"{i * 10}–{i * 10 + 10}%", fill="#142f3a", anchor="mm", font_size=12
        )
    draw.text(
        (34, 338), "GUGiK and © OpenStreetMap contributors · ODbL 1.0", fill="#385265", font_size=14
    )
    meta = PngImagePlugin.PngInfo()
    meta.add_text("CRS", "EPSG:2177")
    canvas.save(path, pnginfo=meta)


def render(summaries: dict[str, dict[str, Any]], rows: list[dict[str, Any]], dest: Path) -> None:
    def pct(v: float | None) -> str:
        return "—" if v is None else f"{v:.2%}"

    values = [r["best_iou"] for r in rows if r["side"] == "lidar"]
    histogram(values, dest / "iou.png")
    lines = [
        "# Roof and wall agreement",
        "",
        "Each 0.5 m pixel contributes once to the area intersection or union. "
        "The overall totals sum district fragments. An outline crossing two areas "
        "can contribute to both. Building matches require IoU ≥ 0.50 with one use per outline.",
        "",
    ]
    for kind, title in [
        ("individual", "Individual OSM features"),
        ("merged", "Shared-wall blocks"),
    ]:
        lines += [
            "## " + title,
            "",
            "| Area | Area IoU | Roofs | Reference | Paired | Precision | Recall | F1 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for district, stats in summaries.items():
            r = stats[kind]
            lines.append(
                f"| {district} | {pct(stats['area_iou'])} | {r['predicted']:,} | "
                f"{r['reference']:,} | {r['matched']:,} | {pct(r['precision'])} | "
                f"{pct(r['recall'])} | {pct(r['f1'])} |"
            )
        lines.append("")
    lines += [
        "## Overlap distribution",
        "",
        "![Best IoU per roof in ten bins](iou.png)",
        "",
        "Bins include their lower bound. The last includes 100%. The histogram "
        "includes unmatched roofs and shows each roof’s best overlap before pairing. "
        "Use pair_iou for accepted pairs.",
        "",
        "## Review candidates",
        "",
        "These are geometry-based flags. Roof overhangs, joined tenements, tree "
        "cover and changes since acquisition can explain differences. Dates alone "
        "cannot establish that a building was added or demolished.",
        "",
    ]
    for reason in sorted({r["reason"] for r in rows}):
        subset = [r for r in rows if r["reason"] == reason]
        lines.append(f"- {reason} · {len(subset):,} records")
    lines += [
        "",
        "GUGiK LiDAR and © [OpenStreetMap contributors]"
        "(https://www.openstreetmap.org/copyright). Derived data under "
        "[ODbL 1.0](OSM-LICENCE.md).",
    ]
    (dest / "compare.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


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
            elif row["partner"] >= 0:
                j = row["partner"]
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
    render(summaries, all_rows, Path("results"))
    Path("results/compare-run.json").write_text(
        json.dumps(
            dict(
                date=datetime.now().astimezone().isoformat(),
                hardware=platform.processor(),
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                crs="EPSG:2177",
                seed=None,
                config="src/wroclaw_lidar/compare.py",
                resolution=RESOLUTION,
                threshold=THRESHOLD,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
