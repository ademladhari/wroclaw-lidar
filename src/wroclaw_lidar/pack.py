"""Cache fixed-size training and validation samples in one portable archive."""

import argparse
import hashlib
import io
import json
import platform
import subprocess
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .classes import mapping
from .download import MANIFEST, Sheet, load
from .prepare import PARTS, Array
from .tiles import iter_chunks, metadata

CONFIG = Path("config/dataset.yaml")
FIELDS = np.dtype(
    [
        ("x", "<u2"),
        ("y", "<u2"),
        ("z", "<i2"),
        ("hag", "<i2"),
        ("intensity", "<u2"),
        ("returns", "u1", (2,)),
        ("rgb", "<u2", (3,)),
        ("target", "u1"),
    ]
)


def sample(
    existing: tuple[Array, Array] | None, values: Array, keys: Array, k: int
) -> tuple[Array, Array]:
    """Lowest random priorities give a uniform sample without replacement."""
    if existing is not None:
        keys = np.concatenate([existing[0], keys])
        values = np.concatenate([existing[1], values])
    if len(keys) > k:
        select = np.argpartition(keys, k - 1)[:k]
        keys, values = keys[select], values[select]
    return keys, values


def cap_density(
    existing: tuple[Array, Array] | None, values: Array, keys: Array, limit: int
) -> tuple[Array, Array]:
    """Keep the lowest random priorities per square metre across all chunks."""
    if limit <= 0:
        raise ValueError("Invalid density")
    if existing is not None:
        keys = np.concatenate([existing[0], keys])
        values = np.concatenate([existing[1], values])
    cells = (values["x"] // 100) + 50 * (values["y"] // 100)
    order = np.lexsort((keys, cells))
    ids = cells[order]
    keep = np.ones(len(ids), dtype=bool)
    keep[limit:] = ids[limit:] != ids[:-limit]
    idx = order[keep]
    return keys[idx], values[idx]


def write_entry(archive: zipfile.ZipFile, name: str, data: bytes) -> None:
    archive.writestr(
        zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=2
    )


def pack_sheet(
    archive: zipfile.ZipFile, sheet: Sheet, config: dict[str, Any], rng: np.random.Generator
) -> tuple[list[dict[str, Any]], Array]:
    with np.load(metadata(sheet)) as data:
        origins, parts = data["origins"], data["split"]
        counts = data["histogram"].sum(axis=1)
    k = config["points"]
    samples: dict[int, tuple[Array, Array]] = {}
    table = mapping()
    moments = np.zeros(3, dtype=np.float64)
    for p, hag, tiles in iter_chunks(sheet, {"train", "validation"}):
        rows = np.empty(len(p), dtype=FIELDS)
        rows["x"] = np.rint((np.asarray(p.x) - origins[tiles, 0]) * 100)
        rows["y"] = np.rint((np.asarray(p.y) - origins[tiles, 1]) * 100)
        rows["z"] = np.rint(np.asarray(p.z) * 100)
        rows["hag"] = hag
        rows["intensity"] = p.intensity
        rows["returns"][:, 0] = p.return_number
        rows["returns"][:, 1] = p.number_of_returns
        rows["rgb"] = np.stack([p.red, p.green, p.blue], axis=1)
        rows["target"] = table[np.asarray(p.classification)]
        train = p.intensity[parts[tiles] == 0].astype(np.float64)
        moments += [len(train), train.sum(), np.square(train).sum()]
        keys = rng.random(len(p))
        order = np.argsort(tiles, kind="stable")
        groups, offsets = np.unique(tiles[order], return_index=True)
        for group, idx in zip(groups, np.split(order, offsets[1:]), strict=True):
            tile = int(group)
            if parts[tile] == 0 and "train_cap" in config:
                samples[tile] = cap_density(
                    samples.get(tile), rows[idx], keys[idx], config["train_cap"]
                )
            else:
                samples[tile] = sample(samples.get(tile), rows[idx], keys[idx], k)
    result = []
    for tile in map(int, np.flatnonzero(parts < 2)):
        if not counts[tile]:
            continue
        keys, points = samples[int(tile)]
        x, y = map(int, origins[tile])
        part = PARTS[parts[tile]]
        capped = {}
        if part == "train" and "train_cap" in config:
            capped["after_cap"] = len(points)
            draw = np.random.default_rng([config["seed"], x, y])
            points = points[draw.choice(len(points), k, replace=len(points) < k)]
            if counts[tile] < k:
                rng.choice(int(counts[tile]), k, replace=True)
        elif len(points) < k:
            points = points[rng.choice(len(points), k, replace=True)]
        name = f"{part}/{x}_{y}.npy"
        buffer = io.BytesIO()
        np.save(buffer, points, allow_pickle=False)
        write_entry(archive, name, buffer.getvalue())
        result.append(
            dict(
                name=name,
                origin=[x, y],
                part=part,
                survey=sheet.survey_date,
                district=sheet.district,
                source_count=int(counts[tile]),
                **capped,
            )
        )
    return result, moments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thin", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(CONFIG.read_text())
    if args.thin:
        config.update(train_cap=4, archive="data/blocks-thin.zip")
    rng = np.random.default_rng(config["seed"])
    archive = Path(config["archive"])
    temp = archive.with_suffix(".partial")
    moments: dict[str, Array] = {}
    records = []
    start = time.perf_counter()
    with zipfile.ZipFile(temp, "w") as file:
        for sheet in load(MANIFEST):
            with np.load(metadata(sheet)) as index:
                if not (index["split"] < 2).any():
                    continue
            print(sheet.sheet_id, flush=True)
            rows, stats = pack_sheet(file, sheet, config, rng)
            records.extend(rows)
            key = sheet.survey_date
            moments[key] = moments.get(key, np.zeros(3)) + stats
        stats_by_date = {}
        for date, (n, total, squares) in moments.items():
            if not n:
                raise ValueError(f"No training reference for {date}")
            stats_by_date[date] = dict(mean=total / n, std=np.sqrt(squares / n - (total / n) ** 2))
        info = dict(
            crs="EPSG:2177",
            height="PL-EVRF2007-NH",
            config=config,
            intensity=stats_by_date,
            blocks=records,
        )
        write_entry(file, "manifest.json", json.dumps(info, sort_keys=True).encode())
    if args.thin:
        with zipfile.ZipFile("data/blocks.zip") as original, zipfile.ZipFile(temp) as thinned:
            for record in records:
                name = record["name"]
                if record["part"] == "validation" and original.read(name) != thinned.read(name):
                    raise ValueError(f"Validation changed at {name}")
    temp.replace(archive)
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    audit = dict(
        date=datetime.now().astimezone().isoformat(),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        seed=config["seed"],
        config=CONFIG.as_posix(),
        hardware=platform.processor(),
        sha256=digest,
        bytes=archive.stat().st_size,
        seconds=time.perf_counter() - start,
        intensity=stats_by_date,
        blocks={part: sum(r["part"] == part for r in records) for part in PARTS},
    )
    if args.thin:
        audit.update(
            train_cap_per_m2=config["train_cap"],
            training_points_after_cap=sum(r.get("after_cap", 0) for r in records),
            identical_validation_blocks=audit["blocks"]["validation"],
        )
    Path(f"results/{archive.stem}.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
