"""Check the real PyG data path with a one-block CPU overfit."""

import json
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch_geometric.loader import DataLoader

from .dataset import Blocks
from .pack import CONFIG


def main() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    path = Path(config["archive"])
    seed = config["seed"]
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    train = Blocks(path, "train")
    validation = Blocks(path, "validation")
    if len(train) != 2425 or len(validation) != 545:
        raise ValueError("Unexpected split size")
    if {r["name"] for r in train.rows} & {r["name"] for r in validation.rows}:
        raise ValueError("Repeated block")
    loader = DataLoader(train, batch_size=8, num_workers=0, shuffle=False)
    start = time.perf_counter()
    count = 0
    for batch in loader:
        if batch.x.shape != (batch.num_graphs * config["points"], 7):
            raise ValueError("Incorrect feature shape")
        if not (torch.isfinite(batch.x).all() and torch.isfinite(batch.pos).all()):
            raise ValueError("Invalid features")
        if not (batch.y.min() >= 0 and batch.y.max() < 5):
            raise ValueError("Invalid labels")
        count += int(batch.num_graphs)
    elapsed = time.perf_counter() - start
    sample = train[0]
    x = torch.cat([sample.pos, sample.x], dim=1)
    y = sample.y
    model = nn.Sequential(
        nn.Linear(10, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 5),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    accuracy = 0.0
    for step in range(1, 1501):
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
        if step % 10 == 0:
            with torch.no_grad():
                accuracy = float((model(x).argmax(dim=1) == y).float().mean())
            if accuracy >= 0.995:
                break
    audit = dict(
        date=datetime.now().astimezone().isoformat(),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        config=CONFIG.as_posix(),
        hardware=platform.processor(),
        seed=seed,
        training_blocks=count,
        validation_blocks=len(validation),
        points=len(y),
        block=train.rows[0]["name"],
        steps=step,
        training_accuracy=accuracy,
        labels=np.bincount(y.numpy(), minlength=5).tolist(),
        load_seconds=elapsed,
        blocks_per_second=count / elapsed,
        torch=str(torch.__version__),
    )
    train.close()
    validation.close()
    print(json.dumps(audit, indent=2))
    if accuracy < 0.99:
        raise ValueError("One-block sanity accuracy below 99%")
    Path("results/loader.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
