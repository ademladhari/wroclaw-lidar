"""One final evaluation with frozen checkpoints and human-corrected reference cores."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import laspy
import numpy as np
import yaml

from . import annotation, infer
from .classes import NAMES, mapping
from .dataset import Array
from .download import MANIFEST, Sheet, load
from .experiments import RUNS
from .prepare import PARTS
from .quality import confusion, scores, table, views
from .tiles import metadata
from .voting import vote

MODELS = Path("results/models.json")
BASELINE = Path("results/baseline.json")
CACHE = Path("data/final")
OUTPUT = Path("results/evaluation.json")
REVIEW = Path("results/errors")


def measure(matrix: Array) -> dict[str, Any]:
    row = scores(matrix)
    row["miou"] = float(np.mean([v for v in row["iou"] if v is not None]))
    return row


def checks() -> tuple[dict[str, Any], dict[str, Any], str]:
    cfg = yaml.safe_load(annotation.CONFIG.read_text())
    labels = [annotation.OUTPUT / f"{stem}.laz" for stem in cfg["tiles"]]
    needed = [MODELS, BASELINE, *labels]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        raise SystemExit("Final evaluation needs " + ", ".join(missing))
    models = json.loads(MODELS.read_text())
    if not any(r["run"] == models["winner"] for r in models["runs"][:5]):
        raise ValueError("No frozen winner")
    annotation.log_access("step 12 final input hashes", "corrected annotations")
    digest = hashlib.sha256()
    for path in [
        *needed,
        infer.CONFIG,
        annotation.CONFIG,
        annotation.INPUT / "manifest.json",
        Path("results/preparation.json"),
        Path("config/classes.yaml"),
        Path("config/baseline.yaml"),
        Path(__file__),
        Path(infer.__file__),
    ]:
        digest.update(path.read_bytes())
    return cfg, models, digest.hexdigest()


def corrected(stem: str, points: Any) -> Array:
    source = laspy.read(annotation.INPUT / f"{stem}.laz")
    for axis in "XYZ":
        if not np.array_equal(source[axis], points[axis]):
            raise ValueError("Annotation order differs from tile")
    _, labels = annotation.compare(source, laspy.read(annotation.OUTPUT / f"{stem}.laz"))
    return np.asarray(mapping()[labels])


def geometry_score(sheet: Sheet, part: str, cfg: dict[str, Any]) -> Array:
    from . import baseline

    params = yaml.safe_load(baseline.CONFIG.read_text())
    val = json.loads(BASELINE.read_text())["validation"]
    selected = val["candidates"][val["best"]]["thresholds"]
    result = np.zeros((5, 5), dtype=np.int64)
    for x, y, p, _, window in infer.windows(sheet, {part}, cfg):
        xyz = np.empty(len(window), dtype=baseline.GEOMETRY)
        xyz["X"] = x + window["x"] / 100.0
        xyz["Y"] = y + window["y"] / 100.0
        xyz["Z"] = window["z"] / 100.0
        xyz["ReturnNumber"], xyz["NumberOfReturns"] = window["returns"].T
        features = baseline.features(xyz, params)
        pred = baseline.classify(features, baseline.relief(features), selected)
        result += confusion(mapping()[np.asarray(p.classification)], pred[: len(p)])
    return result


def requested() -> list[tuple[Sheet, str]]:
    pairs = []
    for sheet in load(MANIFEST):
        with np.load(metadata(sheet)) as data:
            for part in ("test", "unseen"):
                if PARTS.index(part) in data["split"]:
                    pairs.append((sheet, part))
    return pairs


def deep(models: dict[str, Any], cfg: dict[str, Any], labels: dict[str, Any], key: str) -> None:
    import torch

    selection = {r["variant"]: r for r in models["runs"][:2]}
    winner = next(r for r in models["runs"][:5] if r["run"] == models["winner"])
    selection[winner["variant"]] = winner
    predictors = {
        name: infer.Predictor(RUNS / row["run"], row["checkpoint"])
        for name, row in selection.items()
    }
    stats = json.loads(Path("results/blocks.json").read_text())["intensity"]
    origins = {tuple(xy): stem for stem, xy in labels["tiles"].items()}
    REVIEW.mkdir(exist_ok=True)
    for sheet, part in requested():
        path = CACHE / f"{sheet.sheet_id}-{part}-deep.json"
        if path.exists():
            continue
        annotation.log_access("step 12 final model scoring " + key, sheet.sheet_id + " " + part)
        rows = []
        start = time.perf_counter()
        for x, y, p, _, window in infer.windows(sheet, {part}, cfg):
            official = mapping()[np.asarray(p.classification)]
            preds = {"official": official}
            for name, model in predictors.items():
                target, _ = vote(
                    [(np.arange(len(window)), window)],
                    len(window),
                    cfg,
                    stats[sheet.survey_date],
                    model,
                    [cfg["seed"], x, y],
                )
                preds[name] = target[: len(p)]
            stem = origins.get((x, y))
            references = {part: official}
            if stem:
                references["corrected"] = corrected(stem, p)
            for reference, truth in references.items():
                matrices = {n: confusion(truth, v).tolist() for n, v in preds.items()}
                rows.append(dict(x=x, y=y, part=reference, matrices=matrices))
            truth = references.get("corrected", official)
            views(p, truth, preds[winner["variant"]], x, y, CACHE / f"{x}-{y}.png")
        save(
            path,
            dict(
                key=key,
                rows=rows,
                hardware=torch.cuda.get_device_name(),
                seconds=time.perf_counter() - start,
            ),
        )


def save(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def summaries(
    rows: list[dict[str, Any]], base: dict[str, Array], expected: dict[str, int]
) -> dict[str, Any]:
    results = {}
    for part, count in expected.items():
        subset = [r["matrices"] for r in rows if r["part"] == part]
        if not subset:
            raise ValueError(f"No records for {part}")
        matrices = {name: np.sum([r[name] for r in subset], axis=0) for name in subset[0]}
        matrices["geometry"] = base[part]
        if any(int(m.sum()) != count for m in matrices.values()):
            raise ValueError(f"Incomplete coverage for {part}")
        results[part] = {n: measure(m) for n, m in matrices.items()}
    return results


def report(key: str, models: dict[str, Any]) -> None:
    base = {name: np.zeros((5, 5), np.int64) for name in ("test", "unseen")}
    rows = []
    times = []
    for sheet, part in requested():
        for stage in ("deep", "geometry"):
            record = json.loads((CACHE / f"{sheet.sheet_id}-{part}-{stage}.json").read_text())
            if record["key"] != key:
                raise ValueError("Stale final scores")
            times.append(
                dict(
                    sheet=sheet.sheet_id,
                    part=part,
                    stage=stage,
                    device=record["hardware"],
                    seconds=record["seconds"],
                )
            )
            if stage == "deep":
                rows.extend(record["rows"])
            else:
                base[part] += np.asarray(record["matrix"])
    corrected_base = json.loads(BASELINE.read_text())["corrected"]
    base["corrected"] = np.asarray(corrected_base["candidates"][0]["matrix"])
    expected = json.loads(Path("results/classes.json").read_text())["counts"]
    counts = {p: sum(expected[p]) for p in ["test", "unseen"]}
    counts["corrected"] = corrected_base["points"]
    results = summaries(rows, base, counts)
    winner = next(r["variant"] for r in models["runs"][:5] if r["run"] == models["winner"])
    rank = {}
    for row in rows:
        matrix = np.asarray(row["matrices"][winner])
        rank[row["x"], row["y"]] = (measure(matrix)["miou"], row["part"])
    lines = [
        "# Final point evaluation",
        "",
        "Official against itself is a consistency check. "
        "Human scores use the eight selected cores and cannot estimate city-wide accuracy.",
        "",
        "| Reference | Method | Mean IoU |",
        "|---|---|---:|",
    ]
    detail = []
    for part, methods in results.items():
        for name, metrics in methods.items():
            lines.append(f"| {part} | {name} | {metrics['miou']:.2%} |")
            detail.extend(table(f"{part} · {name}", part, name, metrics))
    lines.extend(
        [
            "",
            *detail,
            "## Lowest scoring cores",
            "",
            "Reference, prediction, then disagreements in magenta. Human labels take "
            "precedence where available. Review causes against the images and field notes.",
            "",
            "GUGiK · EPSG:2177 · PL-EVRF2007-NH · " + ", ".join(NAMES),
            "",
        ]
    )
    for (x, y), (value, part) in sorted(rank.items(), key=lambda item: item[1][0])[:30]:
        name = f"{x}-{y}.png"
        (REVIEW / name).write_bytes((CACHE / name).read_bytes())
        lines.extend([f"### {x}, {y} · {part} · {value:.2%}", "", f"![Core](errors/{name})", ""])
    save(
        OUTPUT,
        dict(
            key=key,
            results=results,
            hardware_times=times,
            models=models["winner"],
            date=datetime.now().astimezone().isoformat(),
            config=infer.CONFIG.as_posix(),
            seed=yaml.safe_load(infer.CONFIG.read_text())["seed"],
            commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        ),
    )
    OUTPUT.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--geometry-worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if OUTPUT.exists():
        raise SystemExit("Final scores already recorded. Reuse results/evaluation.json.")
    labels, models, key = checks()
    cfg = yaml.safe_load(infer.CONFIG.read_text())
    if args.gpu_worker:
        deep(models, cfg, labels, key)
        return
    if args.geometry_worker:
        source, part = args.geometry_worker
        sheet = next(s for s, p in requested() if (s.sheet_id, p) == (source, part))
        annotation.log_access("step 12 final geometry " + key, source + " " + part)
        start = time.perf_counter()
        matrix = geometry_score(sheet, part, cfg)
        save(
            CACHE / f"{source}-{part}-geometry.json",
            dict(
                matrix=matrix.tolist(),
                hardware=platform.processor(),
                key=key,
                seconds=time.perf_counter() - start,
            ),
        )
        return
    gpu = Path(".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
    if not gpu.is_file():
        raise SystemExit("Prepare the GPU environment using docs/training.md")
    CACHE.mkdir(parents=True, exist_ok=True)
    for existing in CACHE.glob("*.json"):
        if json.loads(existing.read_text())["key"] != key:
            raise SystemExit("Frozen inputs changed. Review the existing final evaluation.")
    annotation.log_access("step 12 final evaluation preflight", key)
    annotation.check(labels, False)
    subprocess.run([str(gpu), "-m", "wroclaw_lidar.evaluate", "--gpu-worker"], check=True)
    for sheet, part in requested():
        if not (CACHE / f"{sheet.sheet_id}-{part}-geometry.json").exists():
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "wroclaw_lidar.evaluate",
                    "--geometry-worker",
                    sheet.sheet_id,
                    part,
                ],
                check=True,
            )
    report(key, models)


if __name__ == "__main__":
    main()
