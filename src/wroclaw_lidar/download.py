"""Retrieve Wrocław LAZ sheets from the official GUGiK EVRF2007 index."""

import argparse
import csv
import hashlib
import re
import shutil
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, fields, replace
from datetime import date
from http.client import IncompleteRead
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import laspy
import yaml

INDEX = "https://mapy.geoportal.gov.pl/wss/service/PZGIK/DanePomiaroweLidarEVRF2007/WFS/Skorowidze"
CONFIG = Path("config/area.yaml")
LOCK = Path("config/sheets.csv")
MANIFEST = Path("data/manifest.csv")
RAW = Path("data/raw")
RESERVE = 4_000_000_000


@dataclass(frozen=True)
class Sheet:
    sheet_id: str
    district: str
    survey_date: str
    survey_year: int
    height_system: str
    horizontal_system: str
    url: str
    size_bytes: int = 0
    point_count: int = 0
    sha256: str = ""

    @property
    def path(self) -> Path:
        return RAW / f"{self.sheet_id}.laz"


def request(url: str, method: str = "GET", *, offset: int = 0, etag: str = "") -> Any:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in {
        "opendata.geoportal.gov.pl",
        "mapy.geoportal.gov.pl",
    }:
        raise ValueError(f"Unexpected Geoportal URL: {url}")
    time.sleep(0.7)
    headers = {"User-Agent": "wroclaw-lidar/0.1"}
    if offset and etag:
        headers.update({"Range": f"bytes={offset}-", "If-Range": etag})
    return urlopen(Request(url, method=method, headers=headers), timeout=90)


def index_xml(query: str) -> ET.Element:
    with request(f"{INDEX}?SERVICE=WFS&{query}") as response:
        return ET.parse(response).getroot()


def parse_page(root: ET.Element, wanted: dict[str, str], height: str) -> list[Sheet]:
    if not root.tag.endswith("FeatureCollection"):
        raise ValueError(f"Invalid index response: {root.tag}")
    result = []
    for row in root.findall("{*}member"):

        def get(key: str, element: ET.Element = row) -> str:
            return element.findtext(".//{*}" + key, "").strip()

        key = get("godlo")
        if key not in wanted or get("uklad_h") != height or get("format").upper() != "LAZ":
            continue
        survey = date.fromisoformat(get("akt_data/{*}timePosition"))
        result.append(
            Sheet(
                key,
                wanted[key],
                survey.isoformat(),
                survey.year,
                height,
                get("uklad_xy"),
                get("url_do_pobrania"),
            )
        )
    return result


def discover(wanted: dict[str, str], height: str, bbox: list[float]) -> list[Sheet]:
    caps = index_xml("REQUEST=GetCapabilities")
    layers = sorted(
        (
            n.text
            for n in caps.findall(".//{*}FeatureType/{*}Name")
            if n.text and re.fullmatch(r"gugik:SkorowidzDanychPomiarowychLIDAR\d{4}", n.text)
        ),
        reverse=True,
    )
    found: dict[str, Sheet] = {}
    bounds = ",".join(map(str, bbox))
    for layer in layers:
        start = 0
        while True:
            page = index_xml(
                f"VERSION=2.0.0&REQUEST=GetFeature&TYPENAMES={layer}"
                f"&BBOX={bounds},urn:ogc:def:crs:EPSG::4326&COUNT=1000&STARTINDEX={start}"
            )
            for item in parse_page(page, wanted, height):
                if (
                    item.sheet_id not in found
                    or item.survey_date > found[item.sheet_id].survey_date
                ):
                    found[item.sheet_id] = item
            if not page.get("next"):
                break
            count = int(page.attrib["numberReturned"])
            if count <= 0:
                raise ValueError("Empty WFS page with next link")
            start += count
        if found.keys() == wanted.keys():
            return [found[key] for key in wanted]
    raise ValueError(f"Missing index records: {wanted.keys() - found.keys()}")


def save(path: Path, records: list[Sheet]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, [f.name for f in fields(Sheet)], lineterminator="\n")
        writer.writeheader()
        writer.writerows(map(asdict, records))
    tmp.replace(path)


def load(path: Path) -> list[Sheet]:
    with path.open(encoding="utf-8", newline="") as file:
        return [
            Sheet(
                row["sheet_id"],
                row["district"],
                row["survey_date"],
                int(row["survey_year"]),
                row["height_system"],
                row["horizontal_system"],
                row["url"],
                int(row["size_bytes"]),
                int(row["point_count"]),
                row["sha256"],
            )
            for row in csv.DictReader(file)
        ]


def verify(item: Sheet, path: Path) -> Sheet:
    size = path.stat().st_size
    if item.size_bytes and item.size_bytes != size:
        raise ValueError(f"Wrong size: {path}")
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if item.sha256 and digest != item.sha256:
        raise ValueError(f"Checksum mismatch: {path}")
    with laspy.open(path) as reader:
        count = reader.header.point_count
        if not reader.header.are_points_compressed or count < 1:
            raise ValueError(f"Not a populated LAZ: {path}")
        reader.seek(count - 1)
        if len(reader.read_points(1)) != 1 or (item.point_count and count != item.point_count):
            raise ValueError(f"Invalid point count: {path}")
    return replace(item, size_bytes=size, point_count=count, sha256=digest)


def transfer(item: Sheet, tmp: Path, tag: Path) -> None:
    # Resume only when the server confirms the same representation.
    offset = tmp.stat().st_size if tmp.exists() and tag.exists() else 0
    etag = ""
    if offset and offset < item.size_bytes:
        url, _, value = tag.read_text(encoding="utf-8").partition("\n")
        if url == item.url and value.startswith('"'):
            etag = value
    with request(item.url, offset=offset, etag=etag) as response:
        append = response.status == 206
        if append:
            expected = f"bytes {offset}-{item.size_bytes - 1}/{item.size_bytes}"
            if not etag or response.headers.get("Content-Range") != expected:
                raise ValueError(f"Unexpected byte range for {item.sheet_id}")
        elif response.status != 200:
            raise OSError(f"Unexpected HTTP status {response.status}")
        with tmp.open("ab" if append else "wb") as target:
            if not append:
                tag.write_text(item.url + "\n" + response.headers.get("ETag", ""), encoding="utf-8")
            shutil.copyfileobj(response, target, 1024 * 1024)
    if tmp.stat().st_size < item.size_bytes:
        raise OSError(f"Incomplete transfer: {item.sheet_id}")


def fetch(item: Sheet) -> Sheet:
    if item.path.exists():
        return verify(item, item.path)
    tmp = item.path.with_suffix(".part")
    tag = tmp.with_suffix(".etag")
    for attempt in range(5):
        try:
            if shutil.disk_usage(tmp.parent).free < RESERVE + item.size_bytes:
                raise SystemExit("Insufficient space to keep 4 GB free")
            transfer(item, tmp, tag)
            checked = verify(item, tmp)
            tmp.replace(item.path)
            tag.unlink(missing_ok=True)
            return checked
        except (OSError, IncompleteRead) as error:
            if attempt == 4:
                raise
            print(f"Retrying {item.sheet_id}: {error}", flush=True)
            time.sleep(3 * 2**attempt)
    raise RuntimeError(item.sheet_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Check sizes without downloading LAZ")
    parser.add_argument(
        "--refresh", action="store_true", help="Query live index for comparison only"
    )
    args = parser.parse_args()
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    wanted: dict[str, str] = {}
    for district, keys in config["districts"].items():
        for key in keys:
            if key in wanted or not re.fullmatch(r"6\.\d{3}\.\d{2}\.\d{2}\.\d", key):
                raise ValueError(f"Invalid or duplicate sheet: {key}")
            wanted[key] = district
    height = config["height_system"]
    if LOCK.exists() and not args.refresh:
        records = load(LOCK)
        if [(r.sheet_id, r.district) for r in records] != list(wanted.items()) or any(
            r.height_system != height or not r.sha256 for r in records
        ):
            raise ValueError("Sheet lock differs from area.yaml or lacks checksums")
    else:
        records = discover(wanted, height, config["bbox"])
        for i, item in enumerate(records):
            with request(item.url, "HEAD") as reply:
                size = int(reply.headers["Content-Length"])
            records[i] = replace(item, size_bytes=size)
            print(item.sheet_id, item.survey_date, size, flush=True)
    missing = [r for r in records if not r.path.exists()]
    need = sum(r.size_bytes for r in missing)
    free = shutil.disk_usage(".").free
    print(f"{len(records)} sheets, {len(missing)} missing, {need:,} bytes needed, {free:,} free")
    if args.plan or args.refresh:
        return
    if need and need + RESERVE > free:
        raise SystemExit("Insufficient space to keep 4 GB free")
    RAW.mkdir(parents=True, exist_ok=True)
    checked = []
    for i, record in enumerate(records, 1):
        print(f"{i}/{len(records)} {record.sheet_id}", flush=True)
        checked.append(fetch(record))
        save(MANIFEST.with_name("download-progress.csv"), checked)
    save(MANIFEST, checked)
    if not LOCK.exists():
        save(LOCK, checked)
    print(
        f"Downloaded {len(missing)}, verified {len(checked)}. "
        f"{sum(x.size_bytes for x in checked):,} bytes, "
        f"{sum(x.point_count for x in checked):,} points."
    )


if __name__ == "__main__":
    main()
