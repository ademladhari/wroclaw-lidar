# Wrocław LiDAR

An airborne LiDAR study of Wrocław with a working offline reference atlas.
The first RandLA-Net checkpoint has been trained. Human corrections, model
comparisons, final evaluation and public deployment are in progress.

![The Odra and central Wrocław, coloured by official GUGiK point class](results/inspection/odra-classes.png)

## Explore the data

Install [Pixi](https://pixi.sh/) and run these commands from a checkout.

```sh
pixi install --locked
pixi run preview
```

Open `web/atlas.html` in a browser. The preview uses the included inspection imagery
and OSM data, so it works without the raw survey. Choose a study area, zoom in,
switch between classes and hillshade, and select an outline to inspect its mapped
area. Colours represent official survey labels. The public model comparison map
is pending.

The [MapLibre version](docs/web.md) serves the same study areas from a local
PMTiles archive. See the [reference build inventory](results/web-reference.json).

## Measured progress

- [Survey inventory](results/inspection/survey.json) and [district images](docs/data-report.md).
- [Reproducible spatial split](results/preparation.json) and [class frequencies](results/classes.json).
- [Geometry baseline on official validation labels](results/baseline-validation.json).
  The strongest candidate achieved 39.97% mean IoU. Most water returns were
  misclassified as ground. No corrected-test result is available yet.
- [OpenStreetMap extract and district counts](results/osm.json).
- [Packed training blocks](results/blocks.json) and [loader sanity test](results/loader.json).
  The sanity test measures memorization of one training block only.
- [First RandLA-Net run](results/runs/randlanet-none-20261226T225253169828Z/metrics.json)
  reached 84.37% mean IoU and 90.75% building IoU on sampled official validation
  labels. The geometry baseline scores every retained validation point. Direct
  comparison needs identical evaluation points. Both test sets are still sealed.

![Official and predicted classes on a Stare Miasto training core](results/runs/randlanet-none-20261226T225253169828Z/training-view.png)

This [training sample](results/runs/randlanet-none-20261226T225253169828Z/training-view.json)
illustrates possible building mistakes at the tree line and around parked vehicles.

## Pipeline

```sh
pixi run check
pixi run data
pixi run pack
pixi run baseline
pixi run -e model sanity
```

The full data command downloads the [pinned LAZ files](config/sheets.csv).
Keep the raw files with the processed tile indexes. See the [method decisions](docs/decisions.md)
and [GPU instructions](docs/training.md). The [progress log](docs/progress.md) distinguishes
completed checks from commands reserved for later phases.

## Data and limits

LiDAR comes from [GUGiK](https://www.geoportal.gov.pl/en/data/lidar-measurements-lidar/).
Building outlines are © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright)
via [Geofabrik](https://download.geofabrik.de/europe/poland/dolnoslaskie/).
The [OSM-derived database](results/OSM-LICENCE.md) is available under the ODbL.

The study covers selected parts of one city. Survey dates and OSM dates differ.
Laser returns describe roofs, while mapped building outlines often follow walls.
The official building class includes some bridges. No model or final test score
has been published.
