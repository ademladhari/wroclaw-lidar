"""Offline checks for the native libraries used to process the survey."""

import json
from pathlib import Path

import geopandas as gpd
import laspy
import numpy as np
import osmium
import pdal
import rasterio
from osgeo import osr
from shapely.geometry import Point

import wroclaw_lidar

SAMPLE = Path(__file__).parent / "fixtures" / "sample.laz"


def test_local_source_on_path() -> None:
    assert Path(wroclaw_lidar.__file__).resolve().parent == SAMPLE.parents[2] / "src/wroclaw_lidar"


def test_read_compressed_points() -> None:
    cloud = laspy.read(SAMPLE)
    assert cloud.header.are_points_compressed
    assert cloud.header.parse_crs().to_epsg() == 2180
    assert list(cloud.classification) == [0, 2, 3, 4, 5, 6, 7, 8, 12]
    reader = pdal.Pipeline(json.dumps([{"type": "readers.las", "filename": str(SAMPLE)}]))
    assert reader.execute() == len(cloud.points)
    points = reader.arrays[0]
    # PDAL converts the legacy class 12 to an overlap flag on read.
    classes = np.asarray(cloud.classification)
    np.testing.assert_array_equal(points["Overlap"], classes == 12)
    np.testing.assert_array_equal(points["Classification"], np.where(classes == 12, 0, classes))
    for axis in "XYZ":
        np.testing.assert_allclose(points[axis], cloud[axis.lower()], rtol=0, atol=1e-6)


def test_native_dependencies_share_crs() -> None:
    osr.UseExceptions()
    crs = osr.SpatialReference()
    assert crs.ImportFromEPSG(2180) == 0
    assert crs.IsProjected()
    raster_crs = rasterio.crs.CRS.from_wkt(crs.ExportToWkt())
    vector = gpd.GeoSeries([Point(362000, 362000)], crs=raster_crs)
    assert vector.crs.to_epsg() == 2180
    assert osmium.osm.Location(17, 51).valid()
