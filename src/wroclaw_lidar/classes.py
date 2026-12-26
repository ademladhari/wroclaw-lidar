"""Convert official GUGiK LAS codes to project targets and compute training weights."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .prepare import PARTS, SUMMARY, Array

CONFIG = Path("config/classes.yaml")
OUTPUT = Path("results/classes.json")
SCHEMA = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
CLASSES = SCHEMA["classes"]
NAMES = [c["name"] for c in CLASSES]
LAS = np.array([c["las"] for c in CLASSES], dtype=np.uint8)


def mapping() -> Array:
    table = np.full(256, NAMES.index(SCHEMA["fallback"]), dtype=np.uint8)
    used = set()
    for target, c in enumerate(CLASSES):
        for code in c["source"]:
            if code in used or not 0 <= code < 256:
                raise ValueError(f"Invalid source code {code}")
            used.add(code)
            table[code] = target
    return table


def weights(counts: Array) -> Array:
    if np.any(counts <= 0):
        raise ValueError("Missing training class")
    values = 1 / np.sqrt(counts)
    return values / values.mean()


def calculate(records: list[dict[str, Any]]) -> dict[str, Any]:
    table = mapping()
    counts = {}
    for part in PARTS:
        official = np.sum([r["by_split"][part] for r in records if part in r["by_split"]], axis=0)
        if official[7] or official[12]:
            raise ValueError("Unclean input")
        totals = np.zeros(len(NAMES), dtype=np.int64)
        np.add.at(totals, table[: len(official)], official)
        if not (totals > 0).all():
            raise ValueError(f"Missing project label in {part}")
        counts[part] = totals.tolist()
    return dict(
        config=str(CONFIG.as_posix()),
        classes=NAMES,
        las=LAS.tolist(),
        counts=counts,
        weighting=SCHEMA["weighting"],
        weights=weights(np.array(counts["train"])).tolist(),
    )


def main() -> None:
    result = calculate(json.loads(SUMMARY.read_text(encoding="utf-8")))
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = [
        "## Project class balance",
        "",
        "Each cell shows core points and their share within the split. "
        "Weights are inverse square roots of training frequencies scaled to mean one. "
        "Engineering objects in code 6 stay in building for supervision. "
        "Report bridge errors separately during evaluation.",
        "",
        "| Split | " + " | ".join(NAMES) + " |",
        "|---|" + "---:|" * len(NAMES),
    ]
    for name, row in result["counts"].items():
        lines.append(f"| {name} | " + " | ".join(f"{n:,} ({n / sum(row):.2%})" for n in row) + " |")
    lines += [
        "| Loss weight | " + " | ".join(f"{n:.4f}" for n in result["weights"]) + " |",
        "",
        "[Mapping](../config/classes.yaml) · [Counts and weights](../results/classes.json)",
    ]
    report = Path("docs/data-report.md")
    prefix = report.read_text(encoding="utf-8").split("## Project class balance")[0].rstrip()
    report.write_text(prefix + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
