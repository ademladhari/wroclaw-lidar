"""Classify retained points with a validation-selected model and overlapping windows."""

import hashlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import laspy
import numpy as np
import yaml

from .annotation import log_access
from .dataset import Array
from .download import MANIFEST, Sheet, load
from .experiments import RUNS
from .pack import FIELDS
from .prepare import PARTS
from .tiles import iter_chunks, metadata
from .voting import vote

CONFIG = Path("config/infer.yaml")
DEST = Path("data/classified")
SIGNED = np.dtype(
    [(name, "<i2" if name in ("x", "y") else FIELDS[name]) for name in FIELDS.names or ()]
)


def inputs(points: Any, heights: Array, x: int, y: int) -> Array:
    """Reconstruct training inputs, including signed coordinates for halo points."""
    data = np.zeros(len(points), dtype=SIGNED)
    data["x"] = np.rint((np.asarray(points.x) - x) * 100)
    data["y"] = np.rint((np.asarray(points.y) - y) * 100)
    data["z"] = np.rint(np.asarray(points.z) * 100)
    data["hag"] = heights
    data["intensity"] = points.intensity
    data["returns"] = np.column_stack([points.return_number, points.number_of_returns])
    data["rgb"] = np.column_stack([points.red, points.green, points.blue])
    return data


class Predictor:
    def __init__(self, path: Path, sha: str, device: str = "cuda") -> None:
        import torch

        from .models.pointnet2 import PointNet2
        from .models.randlanet import RandLANet

        cfg = yaml.safe_load((path / "config.yaml").read_text())
        self.drop = cfg["drop"]
        self.device = device
        self.net = {"randlanet": RandLANet, "pointnet2": PointNet2}[cfg["model"]]()
        with (path / "best.pt").open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != sha:
                raise ValueError("Selected weights changed")
            file.seek(0)
            self.net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        self.net.to(device).eval()

    def __call__(self, pos: Array, features: Array) -> Array:
        import torch

        if self.drop != "none":
            features[:, :, {"height": 0, "intensity": 1}[self.drop]] = 0
        with torch.inference_mode():
            p = torch.from_numpy(pos).to(self.device)
            x = torch.from_numpy(features).to(self.device)
            return np.asarray(self.net(p, x).softmax(-1).cpu().numpy())


def header_for(source: laspy.LasHeader, cfg: dict[str, Any]) -> laspy.LasHeader:
    header = source.copy()
    if header.parse_crs(prefer_wkt=False).to_string() != cfg["crs"]:
        raise ValueError("Wrong CRS")
    for field, dtype, description in [
        ("PredictedClass", "u1", "Model index 0 through 4"),
        ("Confidence", "f4", "Mean posterior of selected class"),
        ("HeightAboveGround", "f4", "Metres above terrain"),
    ]:
        header.add_extra_dim(
            laspy.ExtraBytesParams(name=field, type=dtype, description=description)
        )
    header.vlrs.append(
        laspy.VLR(
            user_id="wroclaw",
            record_id=1,
            description="Source vertical datum",
            record_data=cfg["vertical"].encode("ascii"),
        )
    )
    return header


def labelled(source: Any, heights: Array, labels: Array, confidence: Array, header: Any) -> Any:
    out = laspy.ScaleAwarePointRecord.zeros(len(source), header=header)
    for name in source.array.dtype.names:
        out.array[name] = source.array[name]
    out.PredictedClass = labels
    out.Confidence = confidence
    out.HeightAboveGround = heights.astype(np.float32) / 100
    return out


def windows(
    sheet: Sheet, parts_wanted: set[str], cfg: dict[str, Any]
) -> Iterator[tuple[int, int, Any, Array, Array]]:
    with np.load(metadata(sheet)) as data:
        origins, parts, counts = data["origins"], data["split"], data["histogram"].sum(1)
    with laspy.open(sheet.path) as source:
        header = source.header
    groups: dict[int, list[tuple[Any, Array]]] = {}
    for p, hag, ids in iter_chunks(sheet, parts_wanted):
        order = np.argsort(ids, kind="stable")
        tiles, offsets = np.unique(ids[order], return_index=True)
        for k, idx in zip(tiles, np.split(order, offsets[1:]), strict=True):
            groups.setdefault(int(k), []).append((p[idx], hag[idx]))
    margin = cfg["halo_m"]
    for i, (left, bottom) in enumerate(origins):
        x, y = int(left), int(bottom)
        if not counts[i] or PARTS[parts[i]] not in parts_wanted:
            continue
        records = groups[i]
        p = laspy.ScaleAwarePointRecord(
            np.concatenate([a.array for a, _ in records]),
            records[0][0].point_format,
            header.scales,
            header.offsets,
        )
        heights = np.concatenate([h for _, h in records])
        if len(p) != counts[i]:
            raise ValueError("Core size mismatch")
        rows = [inputs(p, heights, x, y)]
        neighbors = (np.abs(origins - [x, y]).max(1) <= 50) & (parts == parts[i])
        for j in np.flatnonzero(neighbors):
            if i == j:
                continue
            for other, h in groups.get(int(j), []):
                mask = (
                    (other.x >= x - margin)
                    & (other.x < x + 50 + margin)
                    & (other.y >= y - margin)
                    & (other.y < y + 50 + margin)
                )
                if mask.any():
                    rows.append(inputs(other[mask], h[mask], x, y))
        window = np.concatenate(rows)
        yield x, y, p, heights, window


def classify_sheet(
    sheet: Sheet, predict: Predictor, cfg: dict[str, Any], stats: dict[str, float], path: Path
) -> int:
    with np.load(metadata(sheet)) as data:
        counts = data["histogram"].sum(1)
    with laspy.open(sheet.path) as source:
        header = header_for(source.header, cfg)
    with laspy.open(path, mode="w", header=header) as writer:
        for x, y, p, heights, window in windows(sheet, set(PARTS), cfg):
            labels, probs = vote(
                [(np.arange(len(window)), window)],
                len(window),
                cfg,
                stats,
                predict,
                [cfg["seed"], x, y],
            )
            writer.write_points(labelled(p, heights, labels[: len(p)], probs[: len(p)], header))
    with laspy.open(path) as check:
        if check.header.point_count != int(counts.sum()):
            raise ValueError("Incomplete output")
    return int(counts.sum())


def main() -> None:
    table = Path("results/models.json")
    evaluation = Path("results/evaluation.json")
    if not table.exists() or not evaluation.exists():
        raise SystemExit("Finish validation selection and final evaluation first.")
    gpu = Path(".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
    if Path(sys.prefix).resolve() != Path(".venv").resolve():
        if not gpu.is_file():
            raise SystemExit("Prepare the GPU environment using docs/training.md")
        subprocess.run([str(gpu), "-m", "wroclaw_lidar.infer"], check=True)
        return
    import torch

    report = json.loads(table.read_text())
    if json.loads(evaluation.read_text())["models"] != report["winner"]:
        raise ValueError("Selected model differs from final evaluation")
    winner = next(r for r in report["runs"] if r["run"] == report["winner"])
    predictor = Predictor(RUNS / winner["run"], winner["checkpoint"])
    stats = json.loads(Path("results/blocks.json").read_text())["intensity"]
    cfg = yaml.safe_load(CONFIG.read_text())
    DEST.mkdir(parents=True, exist_ok=True)
    records = []
    for sheet in load(MANIFEST):
        path = DEST / f"{sheet.sheet_id}.laz"
        audit = path.with_suffix(".json")
        if path.exists() and audit.exists():
            row = json.loads(audit.read_text())
            if row["checkpoint"] != winner["checkpoint"] or row["config"] != cfg:
                raise ValueError(f"Stale classified data at {path}")
            with path.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != row["sha256"]:
                    raise ValueError(f"Corrupted output at {path}")
        else:
            print(sheet.sheet_id, flush=True)
            log_access("step 12 final inference " + winner["run"], sheet.sheet_id)
            start = time.perf_counter()
            tmp = path.with_suffix(".partial.laz")
            count = classify_sheet(sheet, predictor, cfg, stats[sheet.survey_date], tmp)
            tmp.replace(path)
            with path.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            row = dict(
                sheet=sheet.sheet_id,
                points=count,
                config=cfg,
                checkpoint=winner["checkpoint"],
                sha256=digest,
                bytes=path.stat().st_size,
                seconds=time.perf_counter() - start,
                date=datetime.now().astimezone().isoformat(),
                hardware=torch.cuda.get_device_name(),
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            )
            audit.write_text(json.dumps(row), encoding="utf-8")
        records.append(row)
    Path("results/inference.json").write_text(
        json.dumps(records, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
