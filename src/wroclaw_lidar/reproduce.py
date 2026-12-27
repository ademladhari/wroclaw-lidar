"""Rebuild the atlas and verify validation metrics from local checkpoints without training."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .experiments import RUNS

TABLE = Path("results/models.json")


def verify(actual: dict[str, Any], record: dict[str, Any]) -> None:
    np.testing.assert_array_equal(actual["confusion"], record["confusion"])
    np.testing.assert_allclose(actual["iou"], record["iou"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(actual["miou"], record["miou"], rtol=0, atol=1e-8)


def validation() -> None:
    import torch
    from torch_geometric.loader import DataLoader

    from .dataset import Blocks
    from .infer import Predictor
    from .train import epoch

    device = torch.device("cuda")
    started = time.perf_counter()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    report = json.loads(TABLE.read_text())
    weights = json.loads(Path("results/classes.json").read_text())["weights"]
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
    verified = []
    checked = set()
    for record in report["runs"]:
        run = RUNS / record["run"]
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        metrics = json.loads((run / "metrics.json").read_text())
        archive = Path("data/blocks-thin.zip" if cfg["thin"] else "data/blocks.zip")
        if archive not in checked:
            with archive.open("rb") as file:
                sha = hashlib.file_digest(file, "sha256").hexdigest()
            if metrics["archive_hash"] != sha:
                raise ValueError(f"Data mismatch in {archive}")
            checked.add(archive)
        net = Predictor(run, record["checkpoint"]).net
        blocks = Blocks(archive, "validation")
        try:
            loader = DataLoader(blocks, batch_size=cfg["batch_size"], shuffle=False)
            result = epoch(net, loader, device, criterion, cfg, None, None)
            verify(result, record)
        finally:
            blocks.close()
        verified.append(
            dict(
                run=record["run"],
                miou=result["miou"],
                checkpoint=record["checkpoint"],
                seed=cfg["seed"],
            )
        )
        print(f"{record['run']} validated", flush=True)
    evidence = dict(
        date=datetime.now().astimezone().isoformat(),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        hardware=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        config=TABLE.as_posix(),
        seconds=time.perf_counter() - started,
        runs=verified,
    )
    Path("results/validation-replay.json").write_text(
        json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-only", action="store_true")
    parser.add_argument("--gpu-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.gpu_worker:
        validation()
        return
    from .preview import main as preview

    preview()
    if args.atlas_only:
        return
    gpu = Path(".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
    paths = [gpu, Path("data/blocks.zip"), Path("data/blocks-thin.zip")]
    paths.extend(RUNS / r["run"] / "best.pt" for r in json.loads(TABLE.read_text())["runs"])
    if missing := [str(p) for p in paths if not p.is_file()]:
        raise SystemExit("Local GPU replay requires " + ", ".join(missing))
    subprocess.run([str(gpu), "-m", "wroclaw_lidar.reproduce", "--gpu-worker"], check=True)
    print("Atlas and validation verified. Final test evaluation remains separate.")


if __name__ == "__main__":
    main()
