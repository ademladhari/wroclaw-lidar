# PointNet++ · Wrocław airborne LiDAR

**Status** · Selected on validation data. No independent test result yet.
The [selection record](../results/models.json) identifies the checkpoint and its
SHA-256. The weights and tracking databases stay local pending release.

## Intended use

Research on airborne point classification and roof extraction in the sampled
areas of Wrocław. The output cannot establish ownership, parcel boundaries,
building legality or change since the flight. The training sample image
illustrates behaviour on seen data.

## Data and method

- GUGiK surveyed the [25 input sheets](../config/sheets.csv) on 12 August 2025.
  [Inspection](../docs/data-report.md) documents the acquisition, native projection
  and class counts. [Processing](../results/preparation.json) preserves EPSG:2177.
- [PointNet++](../src/wroclaw_lidar/models/pointnet2.py) uses the normalized
  coordinates, height above ground, intensity, return information and RGB.
  Ground-relative height relies on an existing terrain estimate derived from
  official ground labels. A new unclassified survey would need its own terrain model.
- The [five targets](../config/classes.yaml) are other, ground, vegetation,
  building and water. Class 6 can include bridges. The model learns this convention.
- [Training](../results/runs/pointnet2-none-20261226T231621749379Z/config.yaml)
  used weighted cross-entropy, AdamW, cosine scheduling and mixed precision on
  a single RTX 5060. The best validation checkpoint occurred at epoch 33.
  Early stopping ended training at epoch 41.

## Results and limitations

[Validation](../results/models.md) used 545 fixed spatial cores with 2,048
sampled points each. Mean IoU was 86.77%. The broad other category had the
lowest IoU at 56.92%. Class performance measures agreement with mapped official
labels. Self-consistency of those labels can overstate real-world accuracy.

The human test cores and unseen Sępolno district remain separate. Do not infer
rural performance from the training-density ablation. The experiment retains
the original ground grid, survey and validation samples. The model’s maximum
posterior is uncalibrated. Inspect ambiguous roofs and bridges individually.

## Sources and licences

Source data come from [GUGiK](https://www.geoportal.gov.pl/en/data/lidar-measurements-lidar/).
Training excludes OSM data. The separate comparison database includes
© [OpenStreetMap contributors](https://www.openstreetmap.org/copyright)
and carries the [ODbL](../results/OSM-LICENCE.md). No checkpoint licence
has been assigned for public redistribution yet.
