# Wrocław LiDAR progress

Read [the plan](../PLAN.md) and continue with the first open step. Run tasks from
the repository root. On this Windows machine, use `.\.tools\pixi.exe` in place
of `pixi` or prepend `$env:Path = "$PWD\.tools;$env:Path"` in PowerShell.

## Phase 1 – Data
- [x] 1. Repo, environment and CI
- [x] 2. Choose the study area and download the tiles
- [x] 3. Inspect the data
- [x] 4. Clean, add height above ground, tile and split

## Phase 2 – Labels and baseline
- [x] 5. Class mapping and training labels
- [ ] 6. Your corrected test tiles
- [ ] 7. Label-quality report
- [ ] 8. Rule-based baseline

## Phase 3 – Model
- [x] 9. Dataset loader
- [x] 10. Train RandLA-Net
- [x] 11. Train PointNet++ and run the comparisons
- [ ] 12. Evaluate, analyse errors, classify the whole area

## Phase 4 – Buildings
- [ ] 13. Building footprints from points
- [x] 14. OpenStreetMap reference buildings
- [ ] 15. Compare with OpenStreetMap

## Phase 5 – Web map and documentation
- [ ] 16. Map data for the web
- [ ] 17. Web map
- [ ] 18. CI, reproducibility and release
- [ ] 19. README, decisions and interview notes

## Step 1 checks · 2026-12-26

Windows x64, Intel Core i7-13700, NVIDIA GeForce RTX 5060 (8,151 MiB).
CPU checks use a synthetic fixture, no random sampling or training.
Configuration in `pixi.toml`, `pixi.lock`, and `pyproject.toml`.

| Command | Observed result |
| --- | --- |
| `pixi install` | Pixi 0.87.0 installed the Windows environment with Python 3.12.16 and locked Windows and Linux. |
| `pixi run --locked pdal --version` | PDAL 2.10.2 |
| `pixi run --locked gdalinfo --version` | GDAL 3.13.4 |
| `make test` | Passed the original two offline tests locally. |
| `pixi run --locked check` | Ruff, strict mypy and three tests passed locally after adding a source import check. |
| `pixi run --locked lint`, `typecheck`, `test` | [CI on 04ac6e7](https://github.com/ademladhari/wroclaw-lidar/actions/runs/51958258380) passed the first two tests on Ubuntu and Windows along with lint and typing. |
| `git check-ignore data/raw/test.laz data/manifest.csv .tools/pixi.exe .pixi/envs/default/python.exe` | All four paths excluded. |

Later Pixi tasks reserve their command names. Implementations arrive in step order.

## Step 2 checks · 2026-12-26

- `pixi run --locked download` queried GUGiK WFS, downloaded 25 sheets dated 2025-08-12, and verified 5,261,651,234 bytes containing 683,141,138 points. See [the checksum list](../config/sheets.csv). Windows x64, i7-13700, config/area.yaml. No random sampling. Transfer launched from 1624d86 with working-tree downloader, updated for resume in 2a4790f.
- `pixi run --locked check` passed locally with nine tests, including paginated date selection, wrong height systems, partial transfers, caching and checksum mismatch.
- [CI on 2a4790f](https://github.com/ademladhari/wroclaw-lidar/actions/runs/51959332267) passed on Windows and Ubuntu.
- `pixi run --locked download` on 2a4790f verified all 25 sheets offline, downloaded zero and returned the same totals.
- `Get-FileHash data/manifest.csv,config/sheets.csv` gave SHA-256 `c240f71056b70c9fa9565e74f751cd1fa0fee4a0153060b1d38bd99af4403219` before and after the second run.

## Step 3 checks · 2026-12-26

- `pixi run --locked inspect` on d9cc861 scanned 683,141,138 points. The [report](data-report.md) includes all 25 sheets, all eight areas and 16 PNGs. See [measurements](../results/inspection/survey.json) and [decisions](decisions.md). CPU only, i7-13700, no random sampling.
- `pixi run --locked check` passed lint, strict typing and 11 tests. The inspection test checks every histogram total against the locked counts, coordinates, areas and every PNG.
- Manual walkthrough still belongs to Adem. Open `data/raw/6.148.12.03.4.laz` in CloudCompare, accept a local display shift if prompted and select the Classification scalar field. Examine roofs, street level and trees for ten minutes. Do not overwrite the source. This is separate from the report checks.

## Step 4 checks · 2026-12-26

Windows x64, i7-13700, no random sampling. Use [the frozen split](../config/area.yaml)
and [PDAL pipeline](../pipelines/clean.json) at c3cea84. The test and unseen
sets are now sealed. Record each authorised annotation or evaluation access.

- `pixi run --locked python -m wroclaw_lidar.prepare` ran twice. `Get-FileHash data/processed/*.npz,results/preparation.json,docs/data-report.md` before and after plus `Compare-Object` found all 27 SHA-256 checksums identical. [Summary](../results/preparation.json) hash `2fb989b8110221855d0b4b7be1ddc6d8b0a9bedf4f6c9ce5a3ead13106d834a9`.
- `pixi run --locked check` passed lint, strict typing and 15 local tests including a real buffered training tile. [CI](https://github.com/ademladhari/wroclaw-lidar/actions/runs/51982712402) passed on both platforms. CI skips the full survey integration test.
- [Class counts](data-report.md#spatial-split) cover all seven retained source codes in every split. The 25 indexed archives use 10,684,006 bytes plus the original LAZ. The 4,000 cores retain 674,290,108 returns. Excluding Sępolno, 68.9% of the tiles train, 15.5% validate and 15.6% test.

## Step 5 checks · 2026-12-26

- `pixi run --locked labels` used the aggregate tables from c3cea84 with [classes.yaml](../config/classes.yaml) on i7-13700, no random sampling. All five labels occur in all four splits. See [class balance](data-report.md#project-class-balance) and [loss weights](../results/classes.json).
- `pixi run --locked check` passed Ruff, mypy and 17 tests. Mapping was checked on the sample LAZ and water code 9. Altering non-training counts left all loss weights unchanged.

## Step 6 · awaiting manual annotation

- `pixi run --locked annotation export` on 2026-12-26 used [eight test cores](../config/annotation.yaml) on CPU without random sampling. Each prefilled LAZ round-tripped exactly, totalling 1,280,745 returns. Files live under `data/annotation/`. Keep the originals and the local manifest intact.
- [Two-page field guide](../labels/field-guide.pdf) rendered and inspected on both pages. See [annotation log](../labels/notes.md). The bridge deck belongs to other in the corrected reference. Tile 08 contains stored construction materials. Active construction was not confirmed.
- `pixi run --locked check` passed 25 local tests. `pixi run annotation check` correctly reported eight missing human corrections. `pixi run annotation repeat` correctly reported both missing repeat labels. One week after the first pass, repeat 04-biskupin and 07-odra from the original prefilled files.

### Test access register

- 2026-12-26 · Step 6 only. Reviewed original classification plots and RGB over the seven normal test areas and eight additional candidate cores to select annotation examples. Exported the eight configured test cores and checked their counts and previews. No model selection or scoring. Sępolno remained excluded. Per-file export and validation events are logged locally in `data/test-access.jsonl`.

## Step 7 · implementation ready for corrections

- `pixi run --locked check` passed 27 tests including known confusion counts, undefined kappa and a kappa of 0.5 on artificial inputs.
- `pixi run --locked quality` correctly reported the ten missing files and produced no quality scores. Run after checking both human passes. Review the generated comparison images and explain actual patterns before marking this step done.

## Step 8 · validation finished, corrected test pending

- `pixi run --locked baseline --resume` scored 94,542,047 validation returns in 545 cores using [four configurations](../config/baseline.yaml). The [results](../results/baseline-validation.json) record 39.97% best mean IoU and 404.67 seconds per nominal km² including reading and testing all four settings. No test points were scored. The baseline code is b66859f and the aggregate was saved on 41d1994. CPU i7-13700, no random sampling.
- Best class IoUs are 6.50% other, 83.52% ground, 69.63% vegetation, 39.48% building and 0.70% water. The confusion matrix contains 630,265 water points predicted as ground. Treat these numbers as validation scores against official labels, separate from the human reference.
- After checking corrected labels, run `pixi run baseline --corrected` once. The command uses the selected thresholds and logs access. Keep the step open until the combined file exists.

## Step 9 checks · independent loader work

- 2026-12-26 · `pixi run --locked pack` at 41d1994 produced `data/blocks.zip`, 87,516,047 bytes. [Packing metadata](../results/blocks.json) includes the hash and intensity statistics. Checked ZIP integrity and every origin against the frozen split. Train 2,425, validation 545, both test sets zero.
- `pixi run --locked check` passed 32 tests including sample selection, shape, orientation, feature bounds and denial of holdout loading. Seed 20261226 in [dataset.yaml](../config/dataset.yaml).
- `pixi run --locked -e model sanity` at 134b9d4 loaded 1,438.12 training blocks/s on the local i7-13700 and overfit one block to 99.56% training accuracy. This is a pipeline sanity check only. [Loader measurements](../results/loader.json).

## Steps 10 and 11 · completed model comparison

- 2026-12-26 · `pixi run --locked -e model python -m pytest -q tests/test_models.py` passed two model tests covering finite outputs, gradients and isolation between batch members.
- `pixi run --locked -e model train --smoke --model randlanet` and the same command with `pointnet2` completed one training batch and one validation batch on the i7-13700 and reloaded the best weights. Seed 20261226, [training configuration](../config/train.yaml), implementation at 0e0ad07. No full model scores or test-set evaluations.
- [GPU notebook](../notebooks/train.ipynb) pins the training code and checks the archive hash. Its three code cells passed Python parsing. [Training instructions](training.md) cover private upload, outputs and the repeat run. The GPU and MLflow paths still require a live GPU session. Do not select or publish a winning model before the comparison runs exist.

- `pixi run --locked pack --thin` on 58ea23b capped the training pool at four returns per m². [Audit](../results/blocks-thin.json) confirms 23,803,847 retained before sampling and 545 byte-identical validation blocks. `pixi run --locked -e model train --smoke --thin` reloaded the checkpoint. `pixi run --locked check` passed 39 tests, including across-chunk density limits and excluding the repeat from model selection.

- 2026-12-27 · `.venv/Scripts/python.exe -m wroclaw_lidar.train --model randlanet` with PYTHONPATH=src, RTX 5060, seed 20261226, 879b920. [First full run](../results/runs/randlanet-none-20261226T225253169828Z/metrics.json) stopped at epoch 46 after 665.83 s. Best sampled validation mean IoU 84.37% at epoch 38. The local checkpoint passed a reload and a SHA-256 check. The repeat and remaining jobs were queued with `python -m wroclaw_lidar.suite results/runs/randlanet-none-20261226T225253169828Z`.
- `python -m wroclaw_lidar.training_view results/runs/randlanet-none-20261226T225253169828Z` applied the saved weights on CPU to a buffered training core. [Image](../results/runs/randlanet-none-20261226T225253169828Z/training-view.png) shows 189,648 core points. Picked a tile with a mixture of buildings, vegetation and ground by training class counts. It provides no evidence of generalization.

- 2026-12-27 · [Full repeat](../results/runs/randlanet-none-20261226T230424500672Z/metrics.json) on the same RTX 5060, seed and configuration ran 46 epochs in 695.81 s. A Python comparison of all 46 validation records (including loss and confusion) found exact equality. Both runs selected epoch 38. `Get-FileHash` on both local best.pt files returned `a73c841b1e163522a9e6cef7f29c10be10625ae16ae4783a56ba0c35e127c458`. Eight epochs without an improvement triggered early stopping. This establishes repeatability on this machine only.

- 2026-12-27 · The GPU suite ran `train --model pointnet2` and `train --drop height` on the same RTX 5060. [PointNet++](../results/runs/pointnet2-none-20261226T231621749379Z/metrics.json) reached 86.77% mean IoU and stopped after 41 epochs. [Without height](../results/runs/randlanet-height-20261226T235130253803Z/metrics.json) RandLA-Net reached 80.24% and stopped after 50 epochs. Both checkpoints passed SHA-256 verification. The [PointNet++ training preview](../results/runs/pointnet2-none-20261226T231621749379Z/training-view.png) uses the same core as the first model. Neither model scored test points.

- 2026-12-27 · `python -m wroclaw_lidar.suite` finished `--drop intensity` and `--thin` then compared all six completed runs on 545 identical validation blocks. [Comparison table](../results/models.md) and [selection record](../results/models.json) include configurations and checkpoint hashes. PointNet++ won with 86.77% mean IoU and 92.74% building IoU. Verified all six saved checkpoints with SHA-256. No human or official test scores were used.
- `python -m wroclaw_lidar.speed` on c59f8ec, seed 20261226, RTX 5060, [config](../config/infer.yaml), measured [full-density speed](../results/inference-speed.json) on three validation cores with 386,973 returns. PointNet++ took 325.7 s/km² and standard RandLA-Net 129.4 s/km². These short measurements exclude disk I/O. Model selection remains frozen.

## Steps 12, 13 and 15 · dependent on human labels and final predictions

- The final evaluation and inference await trained models and manual labels. No test metrics have been produced. The footprint module requires model prediction dimensions and rejects raw survey labels.
- The new GPU environment passed `uv pip check` and a CUDA tensor calculation on the RTX 5060. `pixi run --locked check` passed 40 tests including posterior averaging, padding and missing votes. The integration test round-trips the buffered training tile through LAZ and checks all original fields, the CRS and three extra dimensions. Full-area inference has not run.
- 2026-12-27 · `pixi run --locked check` passed 43 tests. `pixi run --locked evaluate` reported missing models, corrected baseline and eight labels without opening the test sets. `pixi run --locked infer` correctly stopped before inference. The final commands are unverified on real test data. After the first pass, verify label integrity, score the corrected baseline and run evaluation once with the frozen selection. Review the 30 error images and document causes. Then run inference, buildings and comparison.
- `pixi run --locked check` passed 37 tests with the optional torch suite skipped in the geospatial environment. Synthetic tests cover roof heights, mask area, tiny components, one-to-one pairing, the 0.5 threshold, wall sharing and empty layers. The comparison module still needs the real evaluation, mismatch review, report and figures.
- 2026-12-27 · `pixi run --locked check` passed 44 tests, including competing matches, report generation and histogram metadata on synthetic inputs. Real per-district results, confirmed causes and examples are pending model predictions.

## Step 14 checks · independent reference layer

- 2026-12-26 · `pixi run --locked osm` read the dated [Geofabrik input](../config/osm.yaml) in memory and wrote the [OSM GeoPackage](../results/buildings_osm.gpkg). [Statistics](../results/osm.json) include source date, survey dates and counts for eight areas. No model predictions or test scores were used.
- GeoPandas read-back confirmed EPSG:2177, 8,157 valid district fragments, 8,127 distinct OSM features and all 25 sheet IDs. One invalid regional geometry was skipped, with unknown impact on this area. The GeoPackage metadata and [licence](../results/OSM-LICENCE.md) credit OpenStreetMap contributors.
- `pixi run --locked python -m pytest -q tests/test_osm.py` passed clipping tests on a tiny closed way and a two-way multipolygon relation.

## Local reference preview · separate from steps 16 and 17

- `pixi run --locked preview` created `web/atlas.html` with the eight GUGiK study areas, shaded surfaces and OSM footprints. It opens offline. No predicted buildings or IoU scores are displayed.
- `node tests/preview.cjs` passed in headless Chromium at 1344 × 850 and 390 × 844. Checked feature selection, OSM links, district selection, zoom, reset and layer switches. Inspected the rendered layouts. This local reference check does not establish public load time or deployment.

## Step 18 · CPU pipeline smoke

- `pixi run --locked -e model python -m pytest -q tests/test_pipeline.py` passed on Windows. The tiny synthetic tile uses the sample LAZ format with a new EPSG:2177 grid. It exercises cleaning, SMRF, one CPU epoch, posterior voting, LAZ round trip, polygonization and roof matching against a synthetic rectangle. All outputs live in the temporary test directory. Seed 14. The fixed fixture originally overflowed because its offsets were in EPSG:2180. Set the survey CRS and offsets together.
- `pixi run --locked check` passed 40 local tests with both optional torch suites skipped. Linux CI runs both torch suites in the separate model environment. Clean-checkout reproduction and release are still outstanding.
- [CI on ab40752](https://github.com/ademladhari/wroclaw-lidar/actions/runs/52021431705) passed the Linux end-to-end smoke and Playwright checks plus lint, typing and default tests on both operating systems.
- 2026-12-27 · `git clone --depth 1` from GitHub at e2e6b2a, `pixi install --locked`, `pixi run --locked check` and `pixi run --locked preview` passed. The clean checkout passed 43 tests, skipping the local data integration and optional torch tests. Offline HTML SHA-256 matched the working copy exactly. [CI](https://github.com/ademladhari/wroclaw-lidar/actions/runs/52032763745) passed on both platforms.
- `pixi run --locked reproduce` at 08b9bab rebuilt the atlas and [verified the saved checkpoints](../results/validation-replay.json) on the original local inputs. All six confusion matrices matched exactly. Validation replay took 11.31 s on RTX 5060, excluding startup and atlas generation. `pixi run --locked check` passed 45 local tests. Reproducing final test scores and the release still require human data.

## Steps 16 and 17 · local reference package

- 2026-12-27 · `pixi run --locked web-data --reference` built a [reference site](web.md) from eight GUGiK areas and 8,157 OSM fragments. [Inventory](../results/web-reference.json) records the vector archive at 1,868,860 bytes. All files are below 100 MB. No model results appear.
- `node tests/map.cjs` with the loopback server and headless Chromium passed at 1360 × 820 and 390 × 844. PMTiles range requests returned 206. One local run reached idle in 1,723 ms and 1,033 ms respectively on the i7-13700. Public timing, real comparison layers, Potree and deployment remain unchecked.

## Step 19 · interview preparation

- [Working notes](interview-notes.md) include twenty questions and a 274-word walkthrough. A Python check resolved all local links. Update the answers after human review, test evaluation and building comparison. The map GIF and final README approval are outstanding.
