"""CPU end-to-end integration on a tiny synthetic ground/roof scene."""

from pathlib import Path
from typing import Any

import laspy
import numpy as np
import pytest
import yaml
from pyproj import CRS
from shapely.geometry import box

from wroclaw_lidar import baseline, buildings, compare, infer, prepare
from wroclaw_lidar.classes import mapping
from wroclaw_lidar.dataset import Array, transform
from wroclaw_lidar.voting import vote

torch = pytest.importorskip("torch")


def scene(tmp_path: Path) -> Any:
    # Use the fixture record type with a synthetic tile in the survey CRS.
    sample = laspy.read(Path(__file__).parent / "fixtures" / "sample.laz")
    cloud = laspy.LasData(sample.header.copy())
    cloud.header.offsets = np.array([6432250.0, 5664250.0, 100.0])
    cloud.header.add_crs(CRS.from_epsg(2177))
    x, y = np.mgrid[0.25:50:0.5, 0.25:50:0.5]
    roof = ((x > 12) & (x < 32) & (y > 12) & (y < 32)).ravel()
    cloud.points = laspy.ScaleAwarePointRecord.zeros(x.size, header=cloud.header)
    cloud.x, cloud.y = 6432250 + x.ravel(), 5664250 + y.ravel()
    cloud.z = 100.0 + roof * 8
    cloud.classification = np.where(roof, 6, 2).astype("u1")
    cloud.return_number = np.ones(x.size, dtype=np.uint8)
    cloud.number_of_returns = np.ones(x.size, dtype=np.uint8)
    cloud.intensity = np.where(roof, 11000, 1000).astype("u2")
    path = tmp_path / "synthetic.laz"
    cloud.write(path)
    return laspy.read(path)


def test_tiny_pipeline(tmp_path: Path) -> None:
    from wroclaw_lidar.models.randlanet import RandLANet

    torch.set_num_threads(2)
    torch.manual_seed(14)
    rng = np.random.default_rng(14)
    cloud = scene(tmp_path)
    ids, heights, _ = prepare.clean(
        cloud.points,
        np.full(len(cloud.points), 10000),
        np.ones(len(cloud.points), bool),
        prepare.CLEAN.read_text(),
    )
    points = cloud.points[ids]
    cfg = yaml.safe_load(baseline.CONFIG.read_text())
    geom = baseline.features(baseline.geometry(points), cfg)
    rule = baseline.classify(geom, baseline.relief(geom), cfg["candidates"][0])
    assert len(rule) == 10000 and np.any(rule == 3)
    model = RandLANet(k=8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    rows = infer.inputs(points, heights, 6432250, 5664250)
    rows["target"] = mapping()[np.asarray(points.classification)]
    stats = dict(mean=2600.0, std=3600.0)
    # One epoch, each point used once. No external weights, reporting or held-out data.
    for idx in np.array_split(rng.permutation(len(rows)), 25):
        pos, x, target = transform(rows[idx], stats, {})
        optimizer.zero_grad()
        out = model(torch.from_numpy(pos[None]), torch.from_numpy(x[None]))
        loss = torch.nn.functional.cross_entropy(out[0], torch.from_numpy(target))
        loss.backward()
        optimizer.step()
    model.eval()

    def predict(pos: Array, x: Array) -> Array:
        with torch.no_grad():
            return np.asarray(model(torch.from_numpy(pos), torch.from_numpy(x)).softmax(-1))

    cfg = yaml.safe_load(infer.CONFIG.read_text())
    cfg.update(points=400, batch_size=4)
    labels, confidence = vote([(np.arange(len(rows)), rows)], len(rows), cfg, stats, predict, [14])
    header = infer.header_for(cloud.header, cfg)
    path = tmp_path / "classified.laz"
    with laspy.open(path, mode="w", header=header) as writer:
        writer.write_points(infer.labelled(points, heights, labels, confidence, header))
    params = yaml.safe_load(buildings.CONFIG.read_text())
    features, _ = buildings.polygonize(
        buildings.predicted([path], params), (6432250, 5664250, 6432300, 5664300), params
    )
    ref = [box(6432262, 5664262, 6432282, 5664282)]
    roofs = [f["geometry"] for f in features]
    counts, _ = compare.match(roofs, ref)
    assert counts["matched"] == 1
    assert compare.area_counts(roofs, ref)[0] > 0
