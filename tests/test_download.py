import io
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from wroclaw_lidar import download as dl

ITEM = dl.Sheet(
    "6.148.12.03.4",
    "Wrocław",
    "2025-08-12",
    2025,
    "PL-EVRF2007-NH",
    "PL-2000:S6",
    "https://opendata.geoportal.gov.pl/sample.laz",
)
SAMPLE = Path(__file__).parent / "fixtures" / "sample.laz"


class Response(io.BytesIO):
    def __init__(self, content: bytes, status: int = 200, span: str = "") -> None:
        super().__init__(content)
        self.status = status
        self.headers = {"ETag": '"sample"', "Content-Range": span}


@pytest.fixture(autouse=True)
def fixture_space(monkeypatch: pytest.MonkeyPatch) -> None:
    # No multi-GB reservation for the in-memory HTTP fixture.
    monkeypatch.setattr(dl, "RESERVE", 0)


def test_disk_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dl, "RAW", tmp_path)
    with pytest.raises(SystemExit, match="Insufficient space"):
        dl.fetch(replace(ITEM, size_bytes=10**18))


def test_choose_newest_date_across_pages() -> None:
    def page(day: str, more: bool, height: str = ITEM.height_system) -> ET.Element:
        link = 'next="more"' if more else ""
        return ET.fromstring(f"""<FeatureCollection numberReturned="1" {link}>
        <member><Sheet><godlo>{ITEM.sheet_id}</godlo><format>LAZ</format>
        <uklad_h>{height}</uklad_h><uklad_xy>{ITEM.horizontal_system}</uklad_xy>
        <akt_data><timePosition>{day}</timePosition></akt_data>
        <url_do_pobrania>{ITEM.url}</url_do_pobrania></Sheet></member>
        </FeatureCollection>""")

    caps = ET.fromstring(
        "<caps><FeatureType><Name>gugik:SkorowidzDanychPomiarowychLIDAR2025"
        "</Name></FeatureType></caps>"
    )
    replies = [
        caps,
        page("2025-03-20", True),
        page("2025-08-12", True),
        page("2025-10-12", False, "PL-KRON86-NH"),
    ]
    with patch.object(dl, "index_xml", side_effect=replies):
        records = dl.discover({ITEM.sheet_id: ITEM.district}, ITEM.height_system, [51, 17, 52, 18])
    assert records == [ITEM]


def test_round_trip_and_cache_integrity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dl, "RAW", tmp_path)
    with patch.object(dl, "request", return_value=Response(SAMPLE.read_bytes())) as get:
        checked = dl.fetch(ITEM)
        assert checked.point_count == 9
        path = tmp_path / "manifest.csv"
        dl.save(path, [checked])
        assert dl.fetch(dl.load(path)[0]) == checked
        with pytest.raises(ValueError, match="Checksum mismatch"):
            dl.fetch(replace(checked, sha256="0" * 64))
        get.assert_called_once_with(ITEM.url, offset=0, etag="")


def test_partial_file_never_published(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dl, "RAW", tmp_path)
    with patch.object(dl, "request", return_value=Response(b"short")):
        with pytest.raises(OSError, match="Incomplete transfer"):
            dl.transfer(replace(ITEM, size_bytes=100), tmp_path / "test.part", tmp_path / "tag")
    assert not ITEM.path.exists()


@pytest.mark.parametrize("resume", [True, False])
def test_retry_interrupted_transfer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resume: bool
) -> None:
    monkeypatch.setattr(dl, "RAW", tmp_path)
    content = SAMPLE.read_bytes()
    size = len(content)
    reply = (
        Response(content[10:], 206, f"bytes 10-{size - 1}/{size}") if resume else Response(content)
    )
    with (
        patch.object(dl, "request", side_effect=[Response(content[:10]), reply]) as get,
        patch("time.sleep"),
    ):
        assert dl.fetch(replace(ITEM, size_bytes=size)).point_count == 9
        get.assert_called_with(ITEM.url, offset=10, etag='"sample"')
    assert ITEM.path.read_bytes() == content
    assert list(tmp_path.iterdir()) == [ITEM.path]


def test_unexpected_index_link_rejected() -> None:
    with pytest.raises(ValueError, match="Unexpected Geoportal URL"):
        dl.request("https://example.com/file.laz")
