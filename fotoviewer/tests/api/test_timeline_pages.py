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


def test_overview_shows_photos_of_this_day_in_earlier_years(client, tmp_path):
    from datetime import date

    today = date.today()
    if (today.month, today.day) == (2, 29):
        pytest.skip("no earlier year has this day in a simple way")
    make_photo(tmp_path / "memory.jpg", f"{today.year - 2}:{today.month:02}:{today.day:02} 12:00:00")
    make_photo(tmp_path / "recent.jpg", f"{today.year}:{today.month:02}:{today.day:02} 12:00:00")

    html = client.get("/timeline").text

    section = html.split('class="card on-this-day"')[1].split("</section>")[0]
    assert "memory.jpg" in section and "recent.jpg" not in section
    assert f"day-{today.year - 2}-{today.month:02}-{today.day:02}" in section


def test_overview_without_memories_has_no_section(client, library):
    from datetime import date

    if (date.today().month, date.today().day) in ((5, 1), (12, 24)):  # the library's days
        pytest.skip("today is one of the library's days")
    assert "on-this-day" not in client.get("/timeline").text


def test_month_view_has_day_anchors(client, library):
    html = client.get("/timeline", params={"year": 2024, "month": 12}).text
    assert 'id="day-2024-12-24"' in html
