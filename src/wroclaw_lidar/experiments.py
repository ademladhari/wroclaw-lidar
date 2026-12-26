"""Compare completed runs using the same validation blocks and training budget."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

RUNS = Path("results/runs")
VARIANTS = ("randlanet", "pointnet2", "no-height", "no-intensity", "thin")


def collect(path: Path, config: dict[str, Any], hashes: dict[bool, str]) -> dict[str, Any]:
    cfg = yaml.safe_load((path / "config.yaml").read_text())
    metrics = json.loads((path / "metrics.json").read_text())
    if not metrics["complete"] or metrics["smoke"] or cfg["smoke"]:
        raise ValueError(f"{path} is a smoke test or incomplete")
    if any(
        cfg[key] != value
        for key, value in config.items()
        if key not in {"archive", "model", "drop"}
    ):
        raise ValueError(f"Different budget or seed for {path}")
    if metrics["archive_hash"] != hashes[cfg["thin"]]:
        raise ValueError("Unexpected archive")
    with (path / "best.pt").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != metrics["checkpoint_sha256"]:
            raise ValueError("Checkpoint changed")
    rows = metrics["epochs"]
    top = max(rows, key=lambda e: e["validation"]["miou"])
    if top["epoch"] != metrics["best_epoch"] or (
        len(rows) != cfg["epochs"] and len(rows) - top["epoch"] != cfg["patience"]
    ):
        raise ValueError("Checkpoint selection or stopping rule mismatch")
    if cfg["thin"] and cfg["drop"] != "none":
        raise ValueError("Only one ablation at a time")
    variant = "thin" if cfg["thin"] else cfg["model"]
    if cfg["drop"] != "none":
        variant = "no-" + cfg["drop"]
    if variant not in VARIANTS or (variant != "pointnet2" and cfg["model"] != "randlanet"):
        raise ValueError("Unexpected architecture")
    return dict(
        run=path.name,
        variant=variant,
        commit=metrics["commit"],
        seed=cfg["seed"],
        date=metrics["date"],
        hardware=metrics["hardware"],
        checkpoint=metrics["checkpoint_sha256"],
        config=(path / "config.yaml").as_posix(),
        parameters=metrics["parameters"],
        seconds=metrics["wall_seconds"],
        epochs=len(rows),
        best_epoch=top["epoch"],
        validation_seconds=top["validation_seconds"],
        **top["validation"],
    )


def select(records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped = {
        name: sorted([r for r in records if r["variant"] == name], key=lambda r: r["date"])
        for name in VARIANTS
    }
    if any(len(grouped[k]) != (2 if k == "randlanet" else 1) for k in VARIANTS):
        raise ValueError("Need five primary variants plus one RandLA-Net repeat")
    if len({r["run"] for r in records}) != len(records):
        raise ValueError("Repeated run ID")
    if len({r["hardware"] for r in records}) != 1:
        raise ValueError("Compare timings on one GPU type")
    primary = [grouped[name][0] for name in VARIANTS]
    repeat = grouped["randlanet"][1]
    return dict(
        winner=max(primary, key=lambda r: r["miou"])["run"],
        repeat_difference=abs(primary[0]["miou"] - repeat["miou"]),
        runs=primary + [repeat],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=6)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("config/train.yaml").read_text())
    standard = json.loads(Path("results/blocks.json").read_text())
    thin = json.loads(Path("results/blocks-thin.json").read_text())
    n = standard["blocks"]["validation"]
    if thin["identical_validation_blocks"] != n:
        raise ValueError("Validation mismatch")
    hashes = {False: standard["sha256"], True: thin["sha256"]}
    data = select([collect(path, cfg, hashes) for path in args.runs])
    lines = [
        "# Model comparison",
        "",
        "Validation on the fixed 2,048-point samples. Times include loading and scoring. "
        "Seconds per km² refer to nominal sampled area, excluding full-density inference.",
        "",
        "| Run | mIoU | Other | Ground | Vegetation | Building | Water | Parameters | "
        "GPU hours | Validation s/km² |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, record in enumerate(data["runs"]):
        scores = [record["miou"], *record["iou"]]
        values = " | ".join("–" if v is None else f"{100 * v:.2f}%" for v in scores)
        name = "repeat" if i == 5 else record["variant"]
        record["sample_seconds_km2"] = record["validation_seconds"] / (n * 0.0025)
        lines.append(
            f"| [{name}](runs/{record['run']}/metrics.json) | {values} | "
            f"{record['parameters']:,} | {record['seconds'] / 3600:.3f} | "
            f"{record['sample_seconds_km2']:.2f} |"
        )
    lines += [
        "",
        f"Selected by primary validation mIoU only · `{data['winner']}`.",
        f"Repeat difference · {data['repeat_difference'] * 100:.3f} percentage points. "
        "The repeat is excluded from selection.",
    ]
    Path("results/models.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    Path("results/models.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
