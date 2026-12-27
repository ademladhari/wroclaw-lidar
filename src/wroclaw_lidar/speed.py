"""Time full-density inference on the first three validation cores in manifest order."""

import gc
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from .download import MANIFEST, load
from .experiments import RUNS
from .infer import CONFIG, Predictor, windows
from .tiles import metadata
from .voting import vote


def main() -> None:
    report = json.loads(Path("results/models.json").read_text())
    cfg = yaml.safe_load(CONFIG.read_text())
    for sheet in load(MANIFEST):
        with np.load(metadata(sheet)) as index:
            if np.count_nonzero(index["split"] == 1) >= 3:
                break
    else:
        raise ValueError("No sheet with three validation cores")
    stats = json.loads(Path("results/blocks.json").read_text())["intensity"][sheet.survey_date]
    samples = []
    for x, y, p, _, window in windows(sheet, {"validation"}, cfg):
        samples.append((x, y, len(p), window))
        if len(samples) == 3:
            break
    if len(samples) != 3:
        raise ValueError("Expected three validation cores")
    gc.collect()
    cores = [dict(origin=[x, y], count=n, buffered=len(w)) for x, y, n, w in samples]
    timing: dict[str, Any] = dict(
        device=torch.cuda.get_device_name(),
        config=CONFIG.as_posix(),
        seed=cfg["seed"],
        date=datetime.now().astimezone().isoformat(),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        split="validation",
        sheet=sheet.sheet_id,
        crs=cfg["crs"],
        cores=cores,
        runs=[],
    )
    for i, record in enumerate(report["runs"]):
        predictor = Predictor(RUNS / record["run"], record["checkpoint"])
        # One untimed warmup batch per model.
        k = cfg["points"] * cfg["batch_size"]
        vote(
            [(np.arange(k), samples[0][3][:k])],
            k,
            dict(cfg, passes=1),
            stats,
            predictor,
            [cfg["seed"]],
        )
        durations = []
        for x, y, n, w in samples:
            torch.cuda.synchronize()
            start = time.perf_counter()
            labels, probs = vote(
                [(np.arange(len(w)), w)], len(w), cfg, stats, predictor, [cfg["seed"], x, y]
            )
            torch.cuda.synchronize()
            durations.append(time.perf_counter() - start)
            if len(labels) < n or not np.isfinite(probs).all():
                raise ValueError("Invalid prediction")
        name = record["variant"] if i < 5 else "repeat"
        row = dict(
            name=name,
            run=record["run"],
            checkpoint=record["checkpoint"],
            seconds=durations,
            seconds_per_km2=sum(durations) / (len(samples) * 0.0025),
        )
        timing["runs"].append(row)
        print(name, row["seconds_per_km2"], flush=True)
        del predictor
    Path("results/inference-speed.json").write_text(
        json.dumps(timing, indent=2) + "\n", encoding="utf-8"
    )
    page = Path("results/models.md")
    marker = "## Full-density timing"
    lines = [
        page.read_text(encoding="utf-8").split(marker)[0].rstrip(),
        "",
        marker,
        "",
        "Three adjacent Stare Miasto validation cores after a warmup batch on the RTX 5060. "
        "Two randomized passes include the same-split halo, normalization, GPU transfer "
        "and voting. Excludes reading the survey, model loading and writing LAZ. "
        "These [measurements](inference-speed.json) are normalized by the nominal area "
        "of the three cores. Actual throughput varies with density.",
        "",
        "| Model | Seconds | Seconds per km² |",
        "|---|---:|---:|",
    ]
    for row in timing["runs"]:
        lines.append(
            f"| {row['name']} | {sum(row['seconds']):.2f} | {row['seconds_per_km2']:.1f} |"
        )
    page.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
