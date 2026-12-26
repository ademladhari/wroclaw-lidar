# Web map

The [offline atlas](../web/index.html) is built by `pixi run preview`. Open the
generated `web/atlas.html` directly. Its two rasters show official survey classes
and hillshade, with interactive OSM building outlines.

## MapLibre reference build

The HTTP map uses [MapLibre with the PMTiles protocol](https://docs.protomaps.com/pmtiles/maplibre)
and [Tippecanoe](https://github.com/felt/tippecanoe#docker-image). On this Windows
installation the tools are already in place. For a fresh checkout, use Pixi, Node
and Docker Desktop. A local Tippecanoe 2.79.0 executable also works in place of
the Docker image. Run these setup commands once in PowerShell.

```powershell
npm install --prefix .tools/web --ignore-scripts --no-audit --no-fund maplibre-gl@5.24.2 pmtiles@4.5.0
curl.exe --fail --location https://raw.githubusercontent.com/protomaps/PMTiles/main/LICENSE -o .tools/web/pmtiles-LICENSE.txt
docker build --tag wroclaw-tippecanoe:2.79.0 https://github.com/felt/tippecanoe.git#68ab8dcc229f95b8b25877697d5e8d66783af503
```

Build and serve the map locally.

```sh
pixi run --locked web-data --reference
pixi run --locked map
```

Open [the local map](http://127.0.0.1:8017/). The server binds to loopback
and serves only the generated site. Keep it running for browser tests. In a
separate terminal with Playwright and its Chromium runtime installed, run
`node tests/map.cjs`. The test checks HTTP 206 responses, labels, feature
selection, view reset, layers and two viewport sizes. Local idle measurements
exclude the public network.

## Comparison build

After final evaluation, classification, footprint extraction and OSM comparison,
use `pixi run web-data` without the reference flag. This mode requires the actual
comparison database. The archive adds the LiDAR outlines and the comparison
geometry with a roof-height join. Overlap colour uses the accepted pairing when
available and the highest intersection otherwise. The popup distinguishes the
two. Neither a low overlap nor a geometric flag proves a building changed since
the flight.

The survey images form the basemap. Pixels outside downloaded sheets are
transparent. PNG metadata preserve the native CRS and transform. The map places
the corners with WGS84 coordinates and renders vector tiles in Web Mercator.
All browser libraries and assets are served locally. The map credits GUGiK and
© [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
The [ODbL terms](../results/OSM-LICENCE.md) apply to the derived vector data.

The reference build has no predicted scores. The production comparison,
Potree view, deployment and public performance checks are outstanding.
