"""Scan every GUGiK point, preserving original class codes and native coordinates."""

import json
import platform
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import laspy
import numpy as np
from numpy.typing import NDArray
from PIL import Image, PngImagePlugin
from scipy.ndimage import gaussian_filter

from .download import MANIFEST, Sheet, load

OUT = Path("results/inspection")
NAMES = [
    "stare-miasto",
    "nadodrze",
    "kozanow",
    "biskupin",
    "park-szczytnicki",
    "fabryczna",
    "odra",
    "sepolno",
]
COLORS = {
    0: "#918a86",
    1: "#a4a8ae",
    2: "#d6c6a9",
    3: "#b3d976",
    4: "#62ab63",
    5: "#176658",
    6: "#ce5635",
    7: "#c73e95",
    8: "#4943bf",
    9: "#2989cb",
    12: "#ffd65a",
}


def bounds(header: Any) -> tuple[int, int, int, int]:
    x, y = np.floor(header.mins[:2]).astype(int)
    right, top = np.floor(header.maxs[:2]).astype(int) + 1
    return int(x), int(y), int(right), int(top)


def scan(sheet: Sheet, grid: NDArray[np.int64], left: int, top: int) -> dict[str, Any]:
    counts = np.zeros(256, dtype=np.int64)
    overlap = 0
    colored = 0
    with laspy.open(sheet.path) as reader:
        h = reader.header
        crs = h.parse_crs(prefer_wkt=False)
        dims = set(h.point_format.dimension_names)
        x0, y0, x1, y1 = bounds(h)
        if crs is None or crs.to_epsg() != 2177 or (x1 - x0, y1 - y0) != (800, 500):
            raise ValueError(f"Check sheet CRS or dimensions: {sheet.sheet_id}")
        for p in reader.chunk_iterator(500_000):
            c = np.asarray(p.classification)
            counts += np.bincount(c, minlength=256)
            mask = c == 12
            if "overlap" in dims:
                mask |= np.asarray(p.overlap, dtype=bool)
            overlap += int(mask.sum())
            if {"red", "green", "blue"} <= dims:
                colored += int(np.count_nonzero(p.red | p.green | p.blue))
            # Compare height first, then class for reproducible ties, in 1 m cells.
            cols = np.floor(p.x).astype(np.int32) - left
            rows = top - 1 - np.floor(p.y).astype(np.int32)
            values = np.rint(np.asarray(p.z) * 100).astype(np.int64) * 256 + c
            values[(c == 7) | mask] = 0
            np.maximum.at(grid, (rows, cols), values)
    n = int(counts.sum())
    if n != sheet.point_count:
        raise ValueError(f"Unexpected count in {sheet.sheet_id}")
    return dict(
        sheet=sheet.sheet_id,
        district=sheet.district,
        survey=sheet.survey_date,
        created=str(h.creation_date),
        points=n,
        density=n / ((x1 - x0) * (y1 - y0)),
        bbox=[x0, y0, x1, y1],
        crs=crs.to_string(),
        vertical_header=[axis.name for axis in crs.axis_info[2:]],
        vertical_index=sheet.height_system,
        dimensions=sorted(dims),
        rgb_nonzero=colored,
        classes={str(i): int(counts[i]) for i in np.flatnonzero(counts)},
        overlap=overlap,
        las=str(h.version),
        format=h.point_format.id,
    )


def render(grid: NDArray[np.int64], stem: str, left: int, top: int, height: str) -> None:
    palette = np.full((256, 3), 110, dtype=np.uint8)
    for code, color in COLORS.items():
        palette[code] = list(bytes.fromhex(color[1:]))
    classes = palette[grid % 256]
    valid = grid != 0
    surface = (grid // 256) / 100
    smooth = gaussian_filter(surface, 0.9) / np.maximum(
        gaussian_filter(valid.astype(float), 0.9), 1e-8
    )
    dy, dx = np.gradient(smooth)
    sun = (dx + dy + 1.6) / np.sqrt((2 + 1.6**2) * (dx**2 + dy**2 + 1))
    shade = np.clip(81 + sun * 168, 25, 250).astype(np.uint8)
    meta = PngImagePlugin.PngInfo()
    meta.add_text("CRS", f"EPSG:2177 / {height}")
    meta.add_text("GeoTransform", f"{left} 1 0 {top} 0 -1")
    for kind, pixels in [("classes", classes), ("surface", shade)]:
        pixels[~valid] = 255
        Image.fromarray(pixels).save(OUT / f"{stem}-{kind}.png", pnginfo=meta)


def report(rows: list[dict[str, Any]], images: dict[str, str]) -> None:
    codes = sorted({int(k) for row in rows for k in row["classes"]})
    total = sum(r["points"] for r in rows)
    lines = [
        "# Wrocław airborne LiDAR survey",
        "",
        f"GUGiK · {len(rows)} sheets · {len(images)} study areas · {total:,} returns",
        "",
        f"Density ranges from {min(r['density'] for r in rows):.2f} to "
        f"{max(r['density'] for r in rows):.2f} returns/m². "
        f"{total - sum(r['rgb_nonzero'] for r in rows):,} returns have all RGB channels zero.",
        "",
        "The survey date and vertical reference come from the [GUGiK index]"
        "(../config/sheets.csv). The LAZ creation date is a separate header field. "
        "Density counts all returns over the native sheet area, including noise and overlap. "
        "Overlap counts class 12 or the LAS overlap flag once per point.",
        "",
        "[Machine-readable measurements and complete dimension lists]"
        "(../results/inspection/survey.json)",
        "",
        "## Sheet inventory",
        "",
        "| Area | Sheet | Survey | Created | Returns | /m² | XY header | Z header | Z index | "
        "Intensity | Return pair | Angle | RGB | Overlap |",
        "|---|---|---|---|---:|---:|---|---|---|---|---|---|---|---:|",
    ]
    for row in rows:
        dims = set(row["dimensions"])
        attrs = [
            "yes" if required <= dims else "no"
            for required in [
                {"intensity"},
                {"return_number", "number_of_returns"},
                {"red", "green", "blue"},
            ]
        ]
        angle = next((x for x in ("scan_angle", "scan_angle_rank") if x in dims), "absent")
        lines.append(
            f"| {row['district']} | {row['sheet']} | {row['survey']} | {row['created']} | "
            f"{row['points']:,} | {row['density']:.2f} | {row['crs']} | "
            f"{row['vertical_header'] or 'absent'} | {row['vertical_index']} | "
            f"{attrs[0]} | {attrs[1]} | {angle} | {attrs[2]} | "
            f"{100 * row['overlap'] / row['points']:.4f}% |"
        )
    lines += [
        "",
        "## Official class counts",
        "",
        "| Sheet | " + " | ".join(map(str, codes)) + " |",
        "|---|" + "---:|" * len(codes),
    ]
    totals: Counter[str] = Counter()
    for row in rows:
        totals.update(row["classes"])
        lines.append(
            f"| {row['sheet']} | "
            + " | ".join(f"{row['classes'].get(str(k), 0):,}" for k in codes)
            + " |"
        )
    lines += [
        "| Total | " + " | ".join(f"{totals[str(k)]:,}" for k in codes) + " |",
        "",
        "## District views",
        "",
        "North is up. Each pixel represents one metre in EPSG:2177. Both views use the "
        "highest return after excluding noise and overlap. White indicates empty cells. "
        "The surface uses smoothed elevations with northwest illumination. "
        "The class image shows the original code of the highest return.",
        "",
        "Orange marks class 6, which includes buildings and some bridges. Beige is ground "
        "and greens indicate low, medium and high vegetation. Grey is unclassified. "
        "Blue follows the Odra and corresponds to LAS class 9, water. "
        "See the [survey decisions](decisions.md) for the class 8 discrepancy.",
        "",
        " · ".join(f"{k} `{COLORS.get(k, '#6e6e6e')}`" for k in codes),
        "",
        "| Study area | Shaded surface | Official classes |",
        "|---|---|---|",
    ]
    for name, stem in images.items():
        lines.append(
            f"| {name} | ![{name} surface](../{OUT.as_posix()}/{stem}-surface.png) | "
            f"![{name} classes](../{OUT.as_posix()}/{stem}-classes.png) |"
        )
    Path("docs/data-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    sheets = load(MANIFEST)
    OUT.mkdir(parents=True, exist_ok=True)
    images = dict(zip(dict.fromkeys(s.district for s in sheets), NAMES, strict=True))
    rows = []
    for district, stem in images.items():
        group = [s for s in sheets if s.district == district]
        extents = []
        for sheet in group:
            with laspy.open(sheet.path) as f:
                extents.append(bounds(f.header))
        xs, ys, rights, tops = zip(*extents, strict=True)
        left, top = min(xs), max(tops)
        grid = np.zeros((top - min(ys), max(rights) - left), dtype=np.int64)
        for sheet in group:
            row = scan(sheet, grid, left, top)
            print(sheet.sheet_id, row["classes"], flush=True)
            rows.append(row)
        render(grid, stem, left, top, group[0].height_system)
    audit = dict(
        date=datetime.now().astimezone().isoformat(),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        config=["config/area.yaml", "config/sheets.csv"],
        seed=None,
        hardware=platform.processor(),
        sheets=rows,
    )
    (OUT / "survey.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    report(rows, images)


if __name__ == "__main__":
    main()
