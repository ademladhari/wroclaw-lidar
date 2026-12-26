# OpenStreetMap attribution and licence

The OpenStreetMap data in `buildings_osm.gpkg`, the derived district counts in
`osm.json`, and any comparison database derived from these features are
© [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
These databases are available under the
[Open Database Licence 1.0](https://opendatacommons.org/licenses/odbl/1-0/).

The source is the [Geofabrik Dolnośląskie extract](https://download.geofabrik.de/europe/poland/dolnoslaskie/).
The [input record](../config/osm.yaml) identifies the dated download and checksum.
Recreate the reference with `pixi run osm`. This assembles ways and multipolygon
relations, clips them to the selected GUGiK survey sheets, reprojects them to
EPSG:2177, and dissolves parts of the same feature within each study area.
A building crossing two study areas may have a part in each. Use the pair
`osm_type` and `osm_id` for the distinct feature count across the study.
