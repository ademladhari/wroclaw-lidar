# Build plan – LiDAR map of Wrocław

Dec 26, 2026 · adem ladhari

## Rules for the agent

1. One step at a time, in order. Start each session by reading PLAN.md and
docs/progress.md, then continue with the first unticked step.
2. A step is done only when its “Done when” checks pass. Write each check’s command
and a one-line result in docs/progress.md, tick the box, and commit (feat(step-10):
train RandLA-Net).
3. The test tiles are sealed. Once step 4 fixes the split, test tiles are never used for
training, tuning or choosing a checkpoint. Only final evaluations touch them, and each
one is logged.
4. Only measured numbers. Every result records the date, hardware, config file, git
commit and random seed. Nothing goes in the README that isn’t in results/.
5. No data in git. Raw and processed point clouds stay in data/. A download script and a
tile list with checksums recreate them. Only your corrected test tiles and a tiny test
sample are committed.
6. One coordinate system. Keep the coordinate system the LAZ files come in for all
processing, reproject only the OSM data and the web outputs, and write the coordinate
system into every output file.
7. Reproducible training. Each run starts from a config file and a seed, and saves its
checkpoint, config and metrics together, with GPU type and run time.
8. Record decisions. Every choice not in this plan, and every approach that failed, goes in
docs/decisions.md with what, why and what was rejected.
9. Stop at You: items. When a step needs Adem, stop, say exactly what is needed, and
carry on with anything that doesn’t depend on it.
10. Credit the data. Name GUGiK as the LiDAR source. The web map shows “©
OpenStreetMap contributors” linked to openstreetmap.org/copyright, and anything
published that is derived from OSM data is released under the ODbL.

## Overview

An AI coding agent builds, step by step, a pipeline that takes Poland’s national airborne laser
scans (LiDAR) of Wrocław and does five things:

- cleans them;

- trains a deep-learning model to label every point as ground, vegetation, building or
other;

- turns building points into footprint outlines;

- measures how well those outlines match OpenStreetMap;

- shows the result on a public web map.
Steps that only you can do are marked You: and collected in “Your tasks” near the end.
The project is done when this works from a clean checkout:
1. make data downloads the chosen Wrocław tiles from the official source, cleans and
tiles them, and splits them into training, validation and test areas.
2. make train (on a GPU) trains the model. make evaluate reports per-class scores on
test tiles the model never saw, next to a rule-based baseline.
3. make buildings turns building points into footprint polygons. make compare reports
how well they overlap OpenStreetMap’s buildings, overall and per district.
4. A public web page shows the map. Buildings are coloured by how well they match
OpenStreetMap, a click shows the numbers, and a 3D view shows the classified points
for one district.
5. The README reports only measured numbers, each linked to its results file.

## Progress tracker

See [docs/progress.md](docs/progress.md) for all 19 steps and their checks.

## Where the agent works

Run the agent as Claude Code on your laptop. This chat’s cloud workspace has a restricted
network that blocks downloads from the Geoportal, and it has no GPU. Most of the pipeline
runs on a normal CPU; only model training needs a GPU.

| Work | Where | Why |
| --- | --- | --- |
| Download, cleaning, baseline, outlines, OSM comparison, web | Local agent | PDAL, GDAL, disk space and CPU |
| Training and area inference | Local NVIDIA GPU or Kaggle / Colab GPU | CPU training is too slow |
| Test label corrections | You in CloudCompare | Human judgment |

Continue across phase boundaries without stopping, per Adem’s update on 2026-12-26.
Keep the step checks and user tasks above. Every completed step ends with a commit and
a ticked box so a new session can pick up where the last one stopped. Start each session with:
“Read PLAN.md and docs/progress.md, then continue with the next unticked step.”

## You: before step 1

Install Git, pixi (it installs PDAL, GDAL and Python from conda-forge, which is the
reliable way on Windows), Claude Code and CloudCompare (free, for viewing and
labelling point clouds). QGIS is optional but useful for looking at the data on a map.
Free about 20 GB of disk space for raw and processed data. This is a rough estimate;
the agent measures the real size in step 2.
Tell the agent your GPU: in Windows, open Device Manager and look under “Display
adapters”. If there is no NVIDIA card, create a free Kaggle account; it may ask you to
verify a phone number before it gives you GPU time.
Create an empty public GitHub repo named wroclaw-lidar (no README; the agent
adds it) and run gh auth login once.
Save this plan into the repo as PLAN.md (export this doc as Markdown), so the agent
reads it at the start of every session.

## Pipeline

Every result is measured twice: point labels against test tiles the model never saw, then
building outlines against OpenStreetMap.

```mermaid
flowchart TD
    G[GUGiK LAZ] --> P[Clean and tile]
    P --> B[Rule-based baseline]
    P --> M[Model training]
    T[Official training labels] --> M
    H[Hand-corrected test labels] --> E[Score on test tiles]
    B --> E
    M --> E
    E --> F[Building footprints]
    F --> C[Compare with OSM]
    O[Geofabrik buildings] --> C
    C --> W[Web map and 3D view]
```

The official classes train the model; your hand-corrected test tiles judge it, alongside the
rule-based baseline. Only the best model goes on to classify the whole study area and draw
building outlines.

## Tech stack and repo layout

All inputs are open data. The Geoportal says its LIDAR files are free and can be used for any
purpose. Every point already carries an official class: 0 never classified, 2 ground, 3–5 low,
medium and high vegetation, 6 buildings and engineering objects, 7 noise, 8 water, 12
overlap. Density ranges from 4 to 20 points per m², with the highest in cities.
OpenStreetMap buildings come from the Geofabrik extract for Dolnośląskie under the ODbL
licence.

| Component | Choice | Purpose |
| --- | --- | --- |
| Environment | Pixi with conda-forge, Python 3.12, PDAL and GDAL | One lockfile, Windows support |
| Point clouds | PDAL JSON, python-pdal, laspy | Standard LiDAR tools |
| Raster and vector | rasterio, geopandas, shapely 2, pyosmium | Footprints and OSM comparison |
| Deep learning | PyTorch and PyTorch Geometric | RandLA-Net and PointNet++ examples |
| Optional baseline | IGN Myria3D pretrained on French aerial LiDAR | Measure transfer without retraining |
| Tracking | Local MLflow | No account required |
| Labelling | CloudCompare | Free, handles millions of points |
| Web | MapLibre GL JS, PMTiles via tippecanoe, Potree, GitHub Pages | Static map and 3D |
| Quality | ruff, mypy, pytest with tiny sample, GitHub Actions | Continuous checks |

```text
wroclaw-lidar/
  PLAN.md
  pixi.toml
  config/
    area.yaml         Districts, tile IDs and split
    classes.yaml      Official codes to project classes
  pipelines/          PDAL JSON for cleaning, height and tiling
  src/wroclaw_lidar/
    download.py inspect.py prepare.py baseline.py
    dataset.py train.py evaluate.py infer.py
    models/           randlanet.py, pointnet2.py
    buildings.py osm.py compare.py
  labels/             Corrected LAZ files and guide
  web/                MapLibre map and Potree page
  results/            Metrics, confusion matrices, figures and reports
  docs/
    progress.md decisions.md data-report.md label-quality.md
    interview-notes.md
  tests/              Unit tests and tiny sample LAZ
 .github/workflows/
  data/               Never committed. raw/, interim/, processed/
```

## Phase 1 – Data

Get a clean, well-understood slice of Wrocław and fix the train, validation and test split
once, for good. Mistakes here would quietly inflate every later score.

### Step 1 – Repo, environment and CI

- Build: a pixi environment with Python 3.12, PDAL, python-pdal, GDAL, laspy (with LAZ
support), rasterio, geopandas, shapely, pyosmium, ruff, mypy and pytest. A pixi task for
every pipeline stage. `.gitignore` covering data/. A GitHub Actions workflow running
lint, type checks and unit tests through pixi. docs/progress.md and
docs/decisions.md.

- Done when: pixi run test passes on your laptop and in CI. The PDAL and GDAL
versions are recorded in docs/progress.md.

- You: the repo and gh auth login from “Before step 1” must be done.

### Step 2 – Choose the study area and download the tiles

- Build: config/area.yaml lists about 10 km² across different kinds of city: Stare Miasto
(dense historic blocks and courtyards), Nadodrze (tenements), a large housing estate
such as Kozanów or Gądów Mały, villas under tall trees in Biskupin or Sępolno, Park
Szczytnicki, an industrial area, and a stretch of the Odra with its bridges. download.py
reads the Geoportal’s official tile index (its index services list each sheet with its
download link), takes the newest survey for each location in the EVRF2007 height
system, and downloads the LAZ files one at a time with a polite pause. It checks that
each file opens and writes data/manifest.csv (sheet ID, survey year, height system,
link, size, SHA-256).

- Done when: every tile in the area is in the manifest with its checksum, and a second run
downloads nothing. The total size and point count are recorded.

- You: if the agent can’t use the index services (sites change), open the Geoportal’s
“Pobierz dane” module, click one Wrocław sheet, and send the agent the download link
it shows, so the agent can learn the pattern. If that fails too, download the sheets listed
in area.yaml by hand into data/raw/.

### Step 3 – Inspect the data

- Build: inspect.py writes docs/data-report.md with, for every tile: survey date, point
count, density, the coordinate and height systems read from the file headers, which
attributes exist (intensity, return numbers, scan angle, colour), a histogram of the official
classes, and the share of overlap points. It adds a shaded surface image and a class
image per district.

- Done when: the report covers every district. Every surprise (no colour, mixed survey
years, uneven density) has a decisions.md entry saying how it’s handled.

- You: open one tile in CloudCompare, colour it by classification and look around for ten
minutes. Interviewers will ask what the data looks like.

### Step 4 – Clean, add height above ground, tile and split

- Build: PDAL pipelines that remove noise (class 7) and overlap points (class 12) and log
how many were dropped. They also filter remaining outliers, compute each point’s
height above ground from the official ground class, and cut the data into 50 × 50 m
processing tiles with a small buffer. If the files have no colour, record whether to add it
from the free GUGiK orthophoto or to train without it. The split works on 250 × 250 m
blocks, so neighbouring points never land in different splits: about 70% training, 15%
validation, 15% test, with every district type in every split. One whole district is held out
as a second test set, the “unseen district”. The split is frozen in config/area.yaml.

- Done when: a rerun produces identical files (same checksums). docs/data-report.md
has a table of points per class per split, and every class appears in every split.

## Phase 2 – Labels and baseline

The official classes become the training labels, but they contain mistakes. Your hand-
corrected test tiles are the trustworthy yardstick, and labelling them is the part of the
project that proves annotation skill.

### Step 5 – Class mapping and training labels

- Build: config/classes.yaml maps the official codes to five project classes: ground
(2), vegetation (3, 4, 5), building (6), water (8) and other (0 and anything left). Class 6
also contains engineering objects such as bridges; the agent keeps them in “building”
for training, flags them in the error analysis, and records the choice. Class frequencies
per split give the loss weights for training.

- Done when: the mapping is unit-tested on the sample file, and docs/data-report.md
has a class-balance table per split.

### Step 6 – Your corrected test tiles

- Build (agent): pick 8 test tiles of 50 × 50 m that cover every district type and the hard
cases: trees over roofs, courtyards, bridges, cars, construction sites. Export each with
the project classes pre-filled from the official labels. Write a two-page labelling guide
(roofs, walls, chimneys and balconies are building; hedges are vegetation; cars and
street furniture are other; and so on) with a short CloudCompare how-to: the
segmentation tool and editing the classification field.

- You: in CloudCompare, fix every wrongly labelled point in the 8 tiles, following the
guide, and save them into labels/. A week later, label 2 of the tiles again without
looking at your first version; the agent uses this to measure how consistent you are.
Expect roughly half an hour per tile.

- Done when: the 8 tiles pass a format check, and the agent confirms that only the
classification changed: same point count, same coordinates.

### Step 7 – Label-quality report

- Build: docs/label-quality.md compares the official labels with your corrections,
class by class. A confusion table shows where the official classification goes wrong (for
example vegetation on roofs, or walls labelled as ground). It also reports your own
consistency on the twice-labelled tiles (agreement per class and Cohen’s kappa), with
screenshots of typical disagreements.

- Done when: both tables and the images are in the report. Annotator interviews can use
this page as evidence.

### Step 8 – Rule-based baseline

- Build: a classifier that ignores the official classes and works from geometry alone. It
finds ground with PDAL’s SMRF filter, computes height above ground, and adds local
shape features (planarity, scattering, verticality from PDAL’s covariance features).
Thresholds, tuned on validation tiles only, then separate building, vegetation, water and
other.

- Done when: results/baseline.json holds per-class IoU on the validation tiles and on
your corrected test tiles, plus the run time per km².

## Phase 3 – Model

Train both architectures on the same data and budget, compare them honestly, then classify
the whole study area with the winner.

### Step 9 – Dataset loader

- Build: a PyTorch Geometric dataset that samples fixed-size blocks of points from the
processed tiles. Features: coordinates normalised per block, height above ground,
intensity (normalised per survey), return number and number of returns, and colour if
present. Training adds rotation around the vertical axis, flips, small scaling and jitter,
never upside-down flips. Blocks are cached to disk and packed into one archive that a
Kaggle or Colab notebook can attach.

- Done when: unit tests check shapes and feature ranges. A sanity run overfits a single
block to near 100% accuracy, which proves the pipeline can learn. Loading speed is
measured.

- You: if you train on Kaggle, upload the packed training archive as a private Kaggle
dataset. The agent gives you the file and the exact steps. Keep your Kaggle API token
on your laptop; never paste it into the chat.

### Step 10 – Train RandLA-Net

- Build: adapt PyTorch Geometric’s RandLA-Net segmentation example to these features
and five classes. Use weighted cross-entropy, the AdamW optimiser, a cosine learning-
rate schedule, mixed precision, and early stopping on validation mIoU (mean IoU over
the classes). Everything is set in a YAML config and logged to MLflow, and the best
checkpoint is chosen by validation mIoU only. A ready-made notebook (or a local script,
if your laptop has a GPU) clones the repo, runs train.py with a config, and saves
outputs to download.

- Done when: the validation curve has levelled off. results/runs/&lt;run-id&gt;/ holds the
checkpoint, config, metrics, GPU type and run time. A short rerun from the same config
lands within normal noise.

- You: start each notebook run (one click) and download its outputs into the repo; the
agent prepares everything else. Free GPU time has weekly limits, so the agent plans
runs to fit them.

### Step 11 – Train PointNet++ and run the comparisons

- Build: PointNet++ from PyTorch Geometric’s example, trained on the same data with the
same budget. Then RandLA-Net variants that answer real questions: without height
above ground, without intensity, and with points thinned to 4 per m² (rural density) to
test robustness. Optionally, IGN’s French Myria3D model run on Wrocław without
retraining, if its environment installs, with its classes mapped to ours.

- Done when: a comparison table on the validation tiles lists mIoU, per-class IoU,
parameter count, training GPU time and inference speed per km².

### Step 12 – Evaluate, analyse errors, classify the whole area

- Build: a single final evaluation of the rule-based baseline, the official classification,
PointNet++ and RandLA-Net on three test sets: the test tiles with official labels, your
corrected tiles (the most trustworthy), and the unseen district. Confusion matrices for
each. An error analysis groups the 30 worst blocks by cause (trees over roofs, low roofs
taken for ground, bridges, construction, water edges) with images. Then the best model
classifies the entire study area, using overlapping blocks with averaged predictions, and
writes each point’s predicted class and confidence into the tiles.

- Done when: results/evaluation.md has every table and image, and the classified
tiles exist for the whole study area.

## Phase 4 – Buildings

Turn the classified points into building outlines and measure them against OpenStreetMap.
A perfect match is impossible, and the report has to explain why: LiDAR sees roofs (eaves
included) while OSM draws walls, attached tenements merge into one block, and buildings
change between the survey year and today.

### Step 13 – Building footprints from points

- Build: take points the model labels building at least 2.5 m above ground, rasterise them
to a 0.5 m mask, clean the mask with morphological closing and opening, split it into
connected areas, turn those into polygons and simplify them. Each polygon gets its
area, median and maximum roof height above ground, point count and the model’s
average confidence. Pieces under 10 m² are dropped.

- Done when: results/buildings_lidar.gpkg exists, with check images for three
districts and every parameter choice in decisions.md.

### Step 14 – OpenStreetMap reference buildings

- Build: download the Geofabrik Dolnośląskie extract and take every building=*
polygon (ways and multipolygon relations) with pyosmium. Clip them to the study area
and reproject them to the LiDAR coordinate system. Record the extract date next to
each tile’s survey year, because buildings built or demolished in between are a known
cause of mismatch.

- Done when: results/buildings_osm.gpkg exists with counts per district, and a unit
test runs the extraction on a tiny OSM file.

- Stretch: add the official BDOT10k building layer, also free from GUGiK, as a second
reference.

### Step 15 – Compare with OpenStreetMap

- Build: two measures.
1. Area IoU per district: rasterise both layers at 0.5 m and compare building area.
2. Building-level matching: pair LiDAR and OSM outlines, count a match at IoU 0.5 or
more, and report precision, recall, F1 and the IoU distribution. Attached OSM
buildings that share walls are also merged into blocks and matched again, with the
result reported separately.
Every mismatch gets a cause: missing in OSM, missing in the LiDAR result (small sheds,
buildings under trees), merged blocks, changed since the survey, or only an eaves-sized
difference.

- Done when: results/compare.md has the overall and per-district tables, an IoU
histogram and one example image per mismatch cause. results/comparison.gpkg
holds per-building IoU and cause; it is derived from OSM, so it is published under the
ODbL.

## Phase 5 – Web map, CI and documentation

The public map is what recruiters will actually open, so it has to load fast, work on a phone
and explain itself. CI then proves the whole pipeline still runs on every change.

### Step 16 – Map data for the web

- Build: one PMTiles file (built with tippecanoe) holding the LiDAR outlines with heights,
the OSM outlines, and the comparison layer with IoU and mismatch cause, in web
coordinates. For the 3D view, one district’s classified points converted for Potree,
thinned to stay small. Every file stays under 100 MB, GitHub’s limit per file.

- Done when: pixi run web-data builds everything, the file sizes are recorded, and the
files open in a local test page.

### Step 17 – Web map

- Build: a static MapLibre GL JS site. It has:
  - a basemap from a provider whose terms allow this use (not tile.openstreetmap.org,
which OSM says it can’t offer as a free tile service for other sites);
  - buildings coloured by IoU, with a switch between LiDAR and OSM outlines;
  - a popup on click with IoU, heights, mismatch cause and survey year;
  - a summary panel per district;
  - a link to the 3D Potree view, where points are coloured by predicted class and can
be switched to the official classes.
The map shows “© OpenStreetMap contributors” linked to
openstreetmap.org/copyright and credits GUGiK for the LiDAR. GitHub Actions deploys
it to GitHub Pages.

- Done when: the public page loads within 3 seconds on a normal connection (measure
it), works on a phone, and a Playwright smoke test passes in CI.

- You: turn on GitHub Pages in the repo settings, with GitHub Actions as the source.

### Step 18 – CI, reproducibility and release

- Build: CI runs lint, type checks, unit tests, and an end-to-end smoke test on the tiny
sample on every push: prepare, baseline, a one-epoch CPU model, buildings, compare.
pixi run reproduce rebuilds every result from the manifest and the saved
checkpoints, with its run time documented. Release v1.0 attaches the trained
checkpoints and results, plus a model card covering data, classes, scores, limits and
licences.

- Done when: CI is green, the release is published, and a fresh clone running reproduce
on your laptop gives the same evaluation scores within normal noise.

### Step 19 – README, decisions and interview notes

- Build: a README in this order:
1. the result in one line, with real numbers
2. a GIF of the map and the link to the live page
3. the results tables: point classification, then the OSM comparison
4. the pipeline picture
5. how to run it
6. data sources and licences
7. limits: roofs against walls, survey year against OSM date, one city only
Also docs/interview-notes.md : 20 likely questions with short answers from this repo,
plus a two-minute spoken summary. Example questions: Why RandLA-Net over
PointNet++? How did you prevent data leakage? Why can’t IoU with OSM reach 100%?
What was wrong with the official labels? How would you scale this to all of Poland?

- Done when: the agent follows the README in a fresh clone and everything works. Every
number in the README links to the results file it came from.

- You: record a 30–60 second GIF of the web map with ScreenToGif (free on Windows),
approve the README, post the agent’s LinkedIn draft, and practise the interview notes
out loud.

## Your tasks

Everything the agent can’t do for you, in the order it comes up. The biggest one is labelling
the test tiles in step 6; it’s also the part that makes this project count for annotator jobs.
- Before step 1: install Git, pixi, Claude Code and CloudCompare (QGIS optional), and
free about 20 GB of disk.
- Before step 1: tell the agent your GPU model, or that there is none. Without one, create
a free Kaggle account.
- Before step 1: create the empty public wroclaw-lidar repo, run gh auth login, and
save this plan as PLAN.md.
- Step 2: only if the download script can’t reach the Geoportal, send the agent one tile’s
download link or download the listed tiles by hand.
- Step 3: look around one tile in CloudCompare for ten minutes.
- Step 6: correct the 8 test tiles in CloudCompare (about half an hour each), then label 2
of them again a week later.
- Step 9: if training on Kaggle, upload the packed training archive as a private dataset.
- Steps 10–11: start each GPU notebook run and download its outputs into the repo.
- Step 17: turn on GitHub Pages, with GitHub Actions as the source.
- Step 19: record the map GIF, approve the README, post on LinkedIn, and practise the
interview notes out loud.
- After step 19: ask me in this chat to add the project to your AI Data Annotator,
GIS/LiDAR and AI/ML CVs.
Whenever the agent stops at a You: item, it will say exactly what it needs. Never paste
passwords or API tokens into the chat.

## Sources

Pages checked on 26 Dec 2026 for the facts this plan relies on:

- [Geoportal LiDAR](https://geoportal.gov.pl/en/data/lidar-measurements-lidar): the LAZ files are free for any purpose; the official
point classes; density of 4–20 points per m², highest in cities; download through the
“Data for download” layers and the index services; two height systems.

- [GUGiK open data](https://www.gov.pl/web/gugik-en/data): LiDAR, orthophotomaps and the BDOT10k topographic database are
free to download from the Geoportal.

- [Geofabrik Poland extracts](https://download.geofabrik.de/europe/poland.html): a separate Dolnośląskie extract in `.osm.pbf` and GeoPackage
formats.

- [OpenStreetMap copyright and licence](https://www.openstreetmap.org/copyright): ODbL, attribution, share-alike for altered data,
and no free tile service for third parties.

- [OSM community attribution advice](https://wiki.openstreetmap.org/wiki/Attribution): the usual “© OpenStreetMap contributors” credit
with a link to the copyright page.

- [IGN Myria3D](https://github.com/IGNF/myria3d) (BSD-3 licence) and its [pretrained French model](https://huggingface.co/IGNF/FRACTAL-LidarHD_7cl_randlanet): RandLA-Net trained on
French aerial LiDAR with RGB and near-infrared colour at about 40 points per m². How
actively Myria3D is maintained is unclear, which is why it is optional.

- PyTorch Geometric ships RandLA-Net and PointNet++ example scripts
(randlanet_segmentation.py, pointnet2_segmentation.py). I confirmed them from
the package’s file listing; the GitHub page itself couldn’t be opened here because of a
fetch limit, so the agent checks the current versions in step 10.
