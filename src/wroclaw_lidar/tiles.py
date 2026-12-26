"""Read the indexed 50 m cores with optional same-split context."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import laspy
import numpy as np

from .download import MANIFEST, Sheet, load
from .prepare import CHUNK, DEST, PARTS, Array, positions


def metadata(sheet: Sheet) -> Path:
    return DEST / f"{sheet.sheet_id}.npz"


def intersects(bbox: list[int], x: int, y: int, size: int, margin: int) -> bool:
    lft, bot, right, top = bbox
    return (
        lft < x + size + margin
        and right > x - margin
        and bot < y + size + margin
        and top > y - margin
    )


def iter_chunks(
    sheet: Sheet, parts: set[str], target: tuple[int, int, int] | None = None
) -> Iterator[tuple[Any, Array, Array]]:
    """Yield source records, height in cm and tile indices in original order."""
    with np.load(metadata(sheet)) as data, laspy.open(sheet.path) as reader:
        info = json.loads(str(data["metadata"]))
        if sheet.sha256 != info["source_sha256"]:
            raise ValueError("Survey changed since preparation")
        x, y, _, _ = info["bbox"]
        terrain = data["terrain_cm"]
        selected = data["selected"]
        splits = data["split"]
        wanted = np.isin(splits, [PARTS.index(name) for name in parts])
        if not wanted.any():
            return
        for n, (xmin, ymin, xmax, ymax, count) in enumerate(data["chunks"]):
            if target:
                tx, ty, margin = target
                if not intersects(
                    [x + xmin, y + ymin, x + xmax + 1, y + ymax + 1], tx, ty, 50, margin
                ):
                    continue
            start = CHUNK * n
            if reader.points_read != start:
                reader.seek(int(start))
            points = reader.read_points(int(count))
            keep = np.unpackbits(
                selected[start // 8 : (start + count + 7) // 8], count=int(count)
            ).astype(bool)
            i, j = positions(points, x, y)
            ids = (j // 50) * 16 + i // 50
            keep &= wanted[ids]
            if target:
                keep &= (
                    (i + x >= tx - margin)
                    & (i + x < tx + 50 + margin)
                    & (j + y >= ty - margin)
                    & (j + y < ty + 50 + margin)
                )
            if keep.any():
                p = points[keep]
                z = np.rint(np.asarray(p.z) * 100).astype(np.int32)
                yield p, z - terrain[j[keep], i[keep]], ids[keep]


def read_tile(x: int, y: int, part: str, *, buffered: bool = False) -> tuple[Any, Array, Array]:
    """Return records, height in centimetres and core mask. The caller specifies the split."""
    records = []
    heights = []
    matched = False
    expected = 0
    sheets = load(MANIFEST)
    for sheet in sheets:
        with np.load(metadata(sheet)) as data:
            info = json.loads(str(data["metadata"]))
            margin = info["buffer_m"] if buffered else 0
            if not intersects(info["bbox"], x, y, 50, margin):
                continue
            index = np.flatnonzero(np.all(data["origins"] == [x, y], axis=1))
            if len(index):
                k = index.item()
                if PARTS[data["split"][k]] != part:
                    raise ValueError("Requested split does not own this tile")
                expected = int(data["histogram"][k].sum())
                matched = True
    if not matched:
        raise ValueError("Unknown tile origin")
    for sheet in sheets:
        with np.load(metadata(sheet)) as data:
            if not intersects(json.loads(str(data["metadata"]))["bbox"], x, y, 50, margin):
                continue
        for p, hag, _ in iter_chunks(sheet, {part}, (x, y, margin)):
            records.append(p)
            heights.append(hag)
    if not records:
        raise ValueError("Empty tile")
    first = records[0]
    for record in records[1:]:
        if (
            record.point_format != first.point_format
            or not np.array_equal(record.scales, first.scales)
            or not np.array_equal(record.offsets, first.offsets)
        ):
            raise ValueError("Incompatible raw formats")
    merged = laspy.ScaleAwarePointRecord(
        np.concatenate([p.array for p in records]), first.point_format, first.scales, first.offsets
    )
    core = (merged.x >= x) & (merged.x < x + 50) & (merged.y >= y) & (merged.y < y + 50)
    if int(core.sum()) != expected:
        raise ValueError("Core differs from indexed count")
    return merged, np.concatenate(heights), core
