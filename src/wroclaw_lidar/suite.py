"""Run the remaining five GPU jobs serially, then verify and compare all six."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

from .experiments import RUNS, collect

JOBS = [[], ["--model", "pointnet2"], ["--drop", "height"], ["--drop", "intensity"], ["--thin"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path, help="Primary RandLA-Net directory")
    args = parser.parse_args()
    first = args.first
    cfg = yaml.safe_load(Path("config/train.yaml").read_text())
    hashes = {
        flag: json.loads(Path(f"results/{name}.json").read_text())["sha256"]
        for flag, name in [(False, "blocks"), (True, "blocks-thin")]
    }
    initial = first / "metrics.json"
    while not json.loads(initial.read_text())["complete"]:
        if time.time() - initial.stat().st_mtime > 600:
            raise SystemExit("Primary run stalled")
        time.sleep(10)
    if collect(first, cfg, hashes)["variant"] != "randlanet":
        raise ValueError("Expected standard RandLA-Net")
    runs = [first]
    for params in JOBS:
        prior = set(RUNS.iterdir())
        subprocess.run([sys.executable, "-u", "-m", "wroclaw_lidar.train", *params], check=True)
        (run,) = set(RUNS.iterdir()) - prior
        collect(run, cfg, hashes)
        runs.append(run)
    subprocess.run([sys.executable, "-m", "wroclaw_lidar.experiments", *map(str, runs)], check=True)


if __name__ == "__main__":
    main()
