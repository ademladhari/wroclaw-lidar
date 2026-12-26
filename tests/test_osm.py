from pathlib import Path

import geopandas as gpd
from shapely.geometry import box

from wroclaw_lidar.osm import extract


def test_way_and_joined_relation_are_clipped() -> None:
    study = gpd.GeoDataFrame(
        [{"district": "test", "geometry": box(17.1005, 51.099, 17.104, 51.102)}], crs=4326
    ).to_crs(2177)
    polygons, invalid = extract(
        (Path(__file__).parent / "fixtures/buildings.osm").read_bytes(), "osm", study
    )
    assert invalid == 0 and polygons.crs.to_epsg() == 2177
    assert set(zip(polygons.osm_type, polygons.osm_id, strict=True)) == {
        ("way", 11),
        ("relation", 21),
    }
    parts = polygons.set_index("osm_type").area_m2
    assert 0.49 < parts["way"] / parts["relation"] < 0.51
