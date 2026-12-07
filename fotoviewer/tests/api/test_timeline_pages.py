import pytest
from PIL import ExifTags, Image


def make_photo(path, taken=None):
    exif = Image.Exif()
    if taken:
        exif.get_ifd(ExifTags.IFD.Exif)[0x9003] = taken
    Image.new("RGB", (8, 8)).save(path, exif=exif.tobytes())


@pytest.fixture
def library(tmp_path):
    make_photo(tmp_path / "may.jpg", "2023:05:01 09:00:00")
    make_photo(tmp_path / "xmas.jpg", "2024:12:24 20:00:00")
    make_photo(tmp_path / "scan.jpg")


@pytest.mark.parametrize(("language", "month"), [("en", "December"), ("de", "Dezember")])
def test_overview(client, library, language, month):
    html = client.get("/timeline").text
    assert "2024" in html and "2023" in html and month in html
    assert "/timeline?year=2024&month=12" in html
    assert "/timeline?undated=true" in html


@pytest.mark.parametrize(("language", "title"), [("en", "December 24, 2024"), ("de", "24. Dezember 2024")])
def test_month_view_with_day_headings_and_navigation(client, library, language, title):
    html = client.get("/timeline", params={"year": 2024, "month": 12}).text
    assert title in html
    assert "xmas.jpg" in html and "may.jpg" not in html
    assert "/timeline?year=2023&month=5" in html  # previous month with photos


def test_undated_view(client, library):
    html = client.get("/timeline", params={"undated": "true"}).text
    assert "scan.jpg" in html and "xmas.jpg" not in html


def test_invalid_month(client, library):
    assert client.get("/timeline", params={"year": 2024, "month": 13}).status_code == 404


def test_empty_library(client):
    assert client.get("/timeline").status_code == 200


def test_progress_page_while_dates_are_read(client, tmp_path, monkeypatch):
    import time

    monkeypatch.setattr("fotoviewer.services.date_warming.BACKGROUND_FROM", 2)
    for i in range(5):
        make_photo(tmp_path / f"p{i}.jpg", "2022:03:04 05:06:07")

    html = client.get("/timeline").text
    assert '<meta http-equiv="refresh" content="2">' in html
    assert "<progress" in html and "fotoviewer-index-dates" in html

    deadline = time.time() + 10
    while client.app.state.dates_status["running"]:
        assert time.time() < deadline
        time.sleep(0.01)
    html = client.get("/timeline").text
    assert "<progress" not in html and "2022" in html


def test_year_filter_shows_progress_while_dates_are_read(client, tmp_path, fake_services, monkeypatch):
    import numpy as np

    monkeypatch.setattr("fotoviewer.services.date_warming.BACKGROUND_FROM", 2)
    names = [f"p{i}.jpg" for i in range(5)]
    for name in names:
        make_photo(tmp_path / name, "2022:03:04 05:06:07")
    fake_services["image_index"].add_batch("image", names, np.ones((5, 2)))

    assert "<progress" not in client.get("/filter").text  # no year range: dates not needed
    html = client.get("/filter", params={"year_from": "2022"}).text
    assert "<progress" in html
