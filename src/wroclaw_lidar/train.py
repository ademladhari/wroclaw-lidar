"""Train only on the packed training set. Choose checkpoints on validation mIoU."""

import argparse
import hashlib
import json
import math
import platform
import random
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn
from torch_geometric.loader import DataLoader

from .dataset import Blocks
from .models.pointnet2 import PointNet2
from .models.randlanet import RandLANet

CONFIG = Path("config/train.yaml")


def epoch(
    net: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    cfg: dict[str, Any],
    optimizer: Any,
    scaler: Any,
) -> dict[str, Any]:
    training = optimizer is not None
    net.train(training)
    total = 0.0
    count = 0
    matrix = torch.zeros(25, dtype=torch.long, device=device)
    for batch in loader:
        batch = batch.to(device)
        pos = batch.pos.reshape(batch.num_graphs, -1, 3)
        x = batch.x.reshape(batch.num_graphs, -1, 7)
        if cfg["drop"] != "none":
            x[:, :, {"height": 0, "intensity": 1}[cfg["drop"]]] = 0
        if training:
            optimizer.zero_grad(set_to_none=True)
        with (
            torch.set_grad_enabled(training),
            torch.autocast(device_type=device.type, enabled=cfg["mixed_precision"]),
        ):
            logits = net(pos, x).reshape(-1, 5)
            loss = criterion(logits, batch.y)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss")
        if training:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(net.parameters(), cfg["gradient_clip"])
            scaler.step(optimizer)
            scaler.update()
        total += loss.item() * batch.num_graphs
        count += int(batch.num_graphs)
        matrix += torch.bincount(batch.y * 5 + logits.detach().argmax(1), minlength=25)
        if cfg["smoke"]:
            break
    m = matrix.reshape(5, 5).cpu().numpy()
    tp = m.diagonal()
    union = m.sum(0) + m.sum(1) - tp
    if count == 0 or not np.any(union):
        raise ValueError("Empty split")
    return dict(
        loss=total / count,
        confusion=m.tolist(),
        iou=[float(t / u) if u else None for t, u in zip(tp, union, strict=True)],
        miou=float((tp[union > 0] / union[union > 0]).mean()),
    )


def run(cfg: dict[str, Any]) -> Path:
    smoke = cfg["smoke"]
    if not smoke and not torch.cuda.is_available():
        raise SystemExit("Full training requires a CUDA-enabled environment. See docs/training.md.")
    device = torch.device("cpu" if smoke else "cuda")
    if smoke:
        torch.set_num_threads(4)
        cfg.update(epochs=1, batch_size=2, mixed_precision=False)
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if not smoke:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    archive = Path(cfg["archive"])
    with archive.open("rb") as file:
        sha = hashlib.sha256()
        for chunk in iter(lambda: file.read(1024**2), b""):
            sha.update(chunk)
    pack = "blocks-thin" if cfg.get("thin") else "blocks"
    reference = json.loads(Path(f"results/{pack}.json").read_text())
    if sha.hexdigest() != reference["sha256"]:
        raise ValueError("Training archive differs from the verified pack")
    train = Blocks(archive, "train", augment=True)
    valid = Blocks(archive, "validation")
    train_loader = DataLoader(
        train,
        batch_size=cfg["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(valid, batch_size=cfg["batch_size"], shuffle=False)
    weights = json.loads(Path("results/classes.json").read_text())["weights"]
    net = {"randlanet": RandLANet, "pointnet2": PointNet2}[cfg["model"]]().to(device)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["mixed_precision"])
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
    now = datetime.now(UTC)
    variant = "thin" if cfg.get("thin") else cfg["drop"]
    name = f"{cfg['model']}-{variant}-{now:%Y%m%dT%H%M%S%fZ}"
    output = (Path("data/smoke") if smoke else Path("results/runs")) / name
    output.mkdir(parents=True)
    (output / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    info: dict[str, Any] = dict(
        date=now.isoformat(),
        seed=seed,
        archive_hash=sha.hexdigest(),
        hardware=platform.processor() if smoke else torch.cuda.get_device_name(device),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        parameters=sum(p.numel() for p in net.parameters()),
        weights=weights,
        smoke=smoke,
        complete=False,
        epochs=[],
    )
    if not smoke:
        import mlflow

        mlflow.set_tracking_uri("sqlite:///" + str(output / "mlflow.db"))
        mlflow.set_experiment("wroclaw-lidar")
        mlflow.start_run(run_name=name)
        mlflow.log_params(cfg)
    best = -math.inf
    started = time.perf_counter()
    for number in range(1, cfg["epochs"] + 1):
        train.epoch = number
        tr = epoch(net, train_loader, device, criterion, cfg, optimizer, scaler)
        start_val = time.perf_counter()
        va = epoch(net, val_loader, device, criterion, cfg, None, scaler)
        seconds = time.perf_counter() - start_val
        info["epochs"].append(
            dict(
                epoch=number,
                train=tr,
                validation=va,
                validation_seconds=seconds,
                lr=scheduler.get_last_lr()[0],
            )
        )
        if not smoke:
            mlflow.log_metrics(
                {"loss": tr["loss"], "validation_loss": va["loss"], "validation_miou": va["miou"]},
                step=number,
            )
        print(f"{name} epoch {number} validation mIoU {va['miou']:.4f}", flush=True)
        if va["miou"] > best:
            best = va["miou"]
            info.update(best_epoch=number, best_validation_miou=best)
            tmp = output / "weights.tmp"
            torch.save(net.state_dict(), tmp)
            tmp.replace(output / "best.pt")
        scheduler.step()
        info["wall_seconds"] = time.perf_counter() - started
        temp = output / "metrics.tmp"
        temp.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        temp.replace(output / "metrics.json")
        if number - info["best_epoch"] >= cfg["patience"]:
            break
    if not smoke:
        mlflow.log_metric("best_validation_miou", best)
        mlflow.end_run()
    train.close()
    valid.close()
    net.load_state_dict(torch.load(output / "best.pt", map_location=device, weights_only=True))
    with (output / "best.pt").open("rb") as stream:
        info.update(checkpoint_sha256=hashlib.file_digest(stream, "sha256").hexdigest())
    info["complete"] = True
    temp.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    temp.replace(output / "metrics.json")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=CONFIG, type=Path)
    parser.add_argument("--model", choices=["randlanet", "pointnet2"])
    parser.add_argument("--drop", choices=["none", "height", "intensity"])
    parser.add_argument("--archive", type=str)
    parser.add_argument("--thin", action="store_true", help="Use the 4 returns/m² training pack")
    parser.add_argument("--smoke", action="store_true", help="Run one CPU batch in each split")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg["thin"] = args.thin or cfg.get("thin", False)
    if cfg["thin"]:
        cfg["archive"] = "data/blocks-thin.zip"
    for key in ("model", "archive", "drop"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    cfg["smoke"] = args.smoke
    print(run(cfg))


if __name__ == "__main__":
    main()
