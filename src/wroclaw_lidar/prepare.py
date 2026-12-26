"""Build deterministic 50 m point-cloud views without duplicating source returns."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import laspy
import numpy as np
import yaml
from numpy.typing import NDArray
from scipy.ndimage import distance_transform_edt, maximum_filter, minimum_filter

from .download import CONFIG, MANIFEST, Sheet, load
from .inspect import bounds

DEST = Path("data/processed")
CLEAN = Path("pipelines/clean.json")
SUMMARY = Path("results/preparation.json")
PARTS = ("train", "validation", "test", "unseen")
CHUNK = 500_000
Index = dict[tuple[int, int], int]
Array = NDArray[Any]


def partition(rows: list[dict[str, Any]], cfg: dict[str, Any]) -> Index:
    ox, oy = cfg["origin"]
    selected: Index = {}
    for part in (1, 2):
        for group in cfg[PARTS[part]]:
            for i, j in group:
                if (i, j) in selected:
                    raise ValueError("Block assigned twice")
                selected[i, j] = part
    cells: Index = {}
    blocks: Index = {}
    for row in rows:
        left, b, r, t = row["bbox"]
        for x in range(left, r, 50):
            for y in range(b, t, 50):
                key = ((x - ox) // 250, (y - oy) // 250)
                part = 3 if row["district"] == cfg["unseen"] else selected.get(key, 0)
                if (x, y) in cells or blocks.setdefault(key, part) != part:
                    raise ValueError("Block overlaps another split or sheet")
                cells[x, y] = part
    if not selected.keys() <= blocks.keys() or set(cells.values()) != set(range(4)):
        raise ValueError("Unknown block or missing split")
    return cells


def masks(cells: Index, x: int, y: int, buffer: int) -> tuple[Array, Array]:
    # Extend one cell beyond this sheet so that abutting sheets share the same guard.
    parts = np.array(
        [
            [cells.get((i, j), -1) for i in range(x - 50, x + 850, 50)]
            for j in range(y - 50, y + 550, 50)
        ],
        dtype=np.int8,
    )
    full = np.repeat(np.repeat(parts, 50, axis=0), 50, axis=1)
    size = 2 * buffer + 1
    near_min = minimum_filter(np.where(full < 0, 4, full), size)
    near_max = maximum_filter(full, size)
    core = np.s_[50:-50, 50:-50]
    return full[core], (near_min == near_max)[core]


def positions(p: Any, x: int, y: int) -> tuple[Array, Array]:
    return np.floor(p.x).astype(np.int32) - x, np.floor(p.y).astype(np.int32) - y


def terrain(reader: Any, x: int, y: int, parts: Array, valid: Array) -> Array:
    # Accumulate in integer centimetres, then fill holes from same-split ground.
    count = np.zeros(parts.shape, dtype=np.int32)
    summed = np.zeros(parts.shape, dtype=np.int64)
    for p in reader.chunk_iterator(CHUNK):
        i, j = positions(p, x, y)
        take = (np.asarray(p.classification) == 2) & valid[j, i]
        if "overlap" in p.point_format.dimension_names:
            take &= np.asarray(p.overlap) == 0
        at = (j[take], i[take])
        np.add.at(count, at, 1)
        np.add.at(summed, at, np.rint(np.asarray(p.z)[take] * 100).astype(np.int64))
    grid = np.rint(summed / np.maximum(count, 1)).astype(np.int32)
    for part in np.unique(parts):
        source = (parts == part) & (count > 0)
        if not source.any():
            raise ValueError(f"No ground for {PARTS[part]} in sheet at {x},{y}")
        missing = (parts == part) & (count == 0)
        nearest = distance_transform_edt(~source, return_distances=False, return_indices=True)
        grid[missing] = grid[nearest[0][missing], nearest[1][missing]]
    return grid


def clean(p: Any, ground: Array, valid: Array, pipeline: str) -> tuple[Array, Array, Counter[str]]:
    a = np.empty(
        len(p),
        dtype=[
            ("X", "f8"),
            ("Y", "f8"),
            ("Z", "f8"),
            ("GroundZ", "f8"),
            ("Classification", "u1"),
            ("Overlap", "u1"),
            ("PointIdx", "u4"),
        ],
    )
    a["X"], a["Y"], a["Z"] = p.x, p.y, p.z
    a["GroundZ"] = ground / 100
    a["PointIdx"] = np.arange(len(p))
    a["Classification"] = c = np.asarray(p.classification)
    a["Overlap"] = p.overlap if "overlap" in p.point_format.dimension_names else 0
    noise = c == 7
    overlap = ((c == 12) | (a["Overlap"] != 0)) & ~noise
    import pdal

    flow = pdal.Pipeline(pipeline, arrays=[a])
    n = flow.execute()
    out = flow.arrays[0]
    idx = out["PointIdx"]
    inside = valid[idx]
    dropped = Counter(
        noise=int(noise.sum()),
        overlap=int(overlap.sum()),
        outlier=len(p) - int(noise.sum() + overlap.sum()) - n,
        guard=int((~inside).sum()),
    )
    return idx[inside], np.rint(out["HeightAboveGround"][inside] * 100).astype("<i2"), dropped


def process(sheet: Sheet, cells: Index, buffer: int) -> dict[str, Any]:
    path = DEST / f"{sheet.sheet_id}.npz"
    pipeline = CLEAN.read_text(encoding="utf-8")
    totals = np.zeros((160, 32), dtype=np.int64)
    chunks = []
    dropped: Counter[str] = Counter()
    hasher = hashlib.sha256()
    bits = []
    with laspy.open(sheet.path) as reader:
        x, y, right, top = bounds(reader.header)
        parts, valid = masks(cells, x, y, buffer)
        grid = terrain(reader, x, y, parts, valid)
        reader.seek(0)
        for p in reader.chunk_iterator(CHUNK):
            i, j = positions(p, x, y)
            idx, hag, removed = clean(p, grid[j, i], valid[j, i], pipeline)
            keep = np.zeros(len(p), dtype=bool)
            keep[idx] = True
            dropped.update(removed)
            # Store a packed selection per source chunk. Heights are losslessly
            # recoverable from the original cm Z and this sheet's terrain grid.
            bits.append(np.packbits(keep))
            expected = np.rint(np.asarray(p.z)[idx] * 100).astype(np.int32) - grid[j[idx], i[idx]]
            if not np.array_equal(expected, hag):
                raise ValueError("Stored terrain cannot reproduce PDAL heights")
            hasher.update(hag.tobytes())
            chunks.append([int(i.min()), int(j.min()), int(i.max()), int(j.max()), len(p)])
            tile = (j[idx] // 50) * 16 + i[idx] // 50
            code = np.asarray(p.classification)[idx]
            totals += np.bincount(tile * 32 + code, minlength=160 * 32).reshape(160, 32)
    if totals.sum() + dropped.total() != sheet.point_count:
        raise ValueError("Return count diverged")
    coords = [[x + (k % 16) * 50, y + (k // 16) * 50] for k in range(160)]
    split = np.array([cells[i, j] for i, j in coords], dtype=np.uint8)
    meta = dict(
        sheet=sheet.sheet_id,
        source_sha256=sheet.sha256,
        crs="EPSG:2177",
        height=sheet.height_system,
        bbox=[x, y, right, top],
        tile_m=50,
        buffer_m=buffer,
        split_names=PARTS,
        hag_cm_sha256=hasher.hexdigest(),
        dropped=dict(dropped),
    )
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as target:
        np.savez_compressed(
            target,
            metadata=json.dumps(meta, sort_keys=True),
            terrain_cm=grid,
            chunks=chunks,
            selected=np.concatenate(bits),
            origins=coords,
            split=split,
            histogram=totals,
        )
    tmp.replace(path)
    return dict(
        **meta,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        district=sheet.district,
        by_split={
            name: totals[split == n].sum(axis=0).tolist()
            for n, name in enumerate(PARTS)
            if n in split
        },
    )


def summary(records: list[dict[str, Any]], cells: Index) -> None:
    table = []
    for name in PARTS:
        rows = [r for r in records if name in r["by_split"]]
        expected = 1 if name == "unseen" else 7
        if len({r["district"] for r in rows}) != expected:
            raise ValueError(f"Missing districts in {name}")
        counts = np.sum([r["by_split"][name] for r in rows], axis=0)
        if not all(counts[[1, 2, 3, 4, 5, 6, 9]] > 0):
            raise ValueError(f"Missing class in {name}")
        table.append(
            f"| {name} | {list(cells.values()).count(PARTS.index(name))} | "
            + " | ".join(f"{n:,}" for n in counts[[1, 2, 3, 4, 5, 6, 9]])
            + f" | {counts.sum():,} |"
        )
    removed: Counter[str] = Counter()
    for r in records:
        removed.update(r["dropped"])
    lines = [
        "## Spatial split",
        "",
        "Each return belongs to at most one core. Counts exclude the three-metre guard "
        "on either side of split boundaries. Buffered context comes from the same split.",
        "",
        "| Split | 50 m tiles | 1 | 2 | 3 | 4 | 5 | 6 | 9 | Total |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *table,
        "",
        "Excluded points by reason",
        "",
        *[f"- {k} — {v:,}" for k, v in removed.items()],
    ]
    path = Path("docs/data-report.md")
    before = path.read_text(encoding="utf-8").split("## Spatial split")[0].rstrip()
    path.write_text(before + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    SUMMARY.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["split"]
    rows = json.loads(Path("results/inspection/survey.json").read_text(encoding="utf-8"))["sheets"]
    cells = partition(rows, cfg)
    DEST.mkdir(parents=True, exist_ok=True)
    records = []
    for i, sheet in enumerate(load(MANIFEST), 1):
        print(f"{i}: {sheet.sheet_id}", flush=True)
        records.append(process(sheet, cells, cfg["buffer_m"]))
    summary(records, cells)


if __name__ == "__main__":
    main()
