from datetime import date

from PIL import ExifTags, Image

from fotoviewer.services.date_cache import DateCache
from fotoviewer.services.timeline import adjacent_months, photos_of_month, timeline_overview, undated_photos


def make_photo(path, taken=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    if taken:
        exif.get_ifd(ExifTags.IFD.Exif)[0x9003] = taken
    Image.new("RGB", (8, 8)).save(path, exif=exif.tobytes())


def library(tmp_path):
    make_photo(tmp_path / "a.jpg", "2023:05:02 10:00:00")
    make_photo(tmp_path / "b.jpg", "2023:05:01 09:00:00")
    make_photo(tmp_path / "sub" / "c.jpg", "2023:05:01 18:00:00")
    make_photo(tmp_path / "d.jpg", "2024:12:24 20:00:00")
    make_photo(tmp_path / "scan.jpg")
    return str(tmp_path)


def test_overview_groups_years_and_months_newest_first(tmp_path):
    overview = timeline_overview(library(tmp_path), DateCache())

    assert [y["year"] for y in overview["years"]] == [2024, 2023]
    may = overview["years"][1]["months"][0]
    assert may == {"month": 5, "count": 3, "cover": "b.jpg"}  # first photo of the month
    assert overview["undated_count"] == 1
    assert overview["total"] == 5


def test_month_photos_grouped_by_day_in_order(tmp_path):
    days = photos_of_month(library(tmp_path), DateCache(), 2023, 5)
    assert days == [
        {"day": date(2023, 5, 1), "photos": ["b.jpg", "sub/c.jpg"]},
        {"day": date(2023, 5, 2), "photos": ["a.jpg"]},
    ]
    assert photos_of_month(str(tmp_path), DateCache(), 2023, 6) == []


def test_undated_photos(tmp_path):
    assert undated_photos(library(tmp_path), DateCache()) == ["scan.jpg"]


def test_adjacent_months(tmp_path):
    overview = timeline_overview(library(tmp_path), DateCache())
    assert adjacent_months(overview, 2023, 5) == (None, (2024, 12))
    assert adjacent_months(overview, 2024, 12) == ((2023, 5), None)


def test_dates_from_names_fill_unknown_month_and_day(tmp_path):
    make_photo(tmp_path / "2007.08.19 Canyoning" / "290.jpg")
    make_photo(tmp_path / "2007 Sommer" / "x.jpg")
    make_photo(tmp_path / "2007.08 Urlaub" / "y.jpg")
    make_photo(tmp_path / "misc" / "z.jpg")

    overview = timeline_overview(str(tmp_path), DateCache())
    (year,) = overview["years"]
    assert year["year"] == 2007 and year["count"] == 3
    assert [m["month"] for m in year["months"]] == [8, 0]  # unknown month last
    assert overview["undated_count"] == 1

    days = photos_of_month(str(tmp_path), DateCache(), 2007, 8)
    assert days == [
        {"day": date(2007, 8, 19), "photos": ["2007.08.19 Canyoning/290.jpg"]},
        {"day": None, "photos": ["2007.08 Urlaub/y.jpg"]},
    ]
    assert photos_of_month(str(tmp_path), DateCache(), 2007, 0) == [{"day": None, "photos": ["2007 Sommer/x.jpg"]}]
    assert adjacent_months(overview, 2007, 8) == (None, (2007, 0))


def test_overview_and_month_reuse_precomputed_photos(tmp_path):
    from fotoviewer.services.timeline import dated_photos

    path = library(tmp_path)
    photos = dated_photos(path, DateCache())
    (tmp_path / "a.jpg").unlink()  # the precomputed list is used, not the disk

    assert timeline_overview(path, DateCache(), photos=photos)["total"] == 5
    assert [d["photos"] for d in photos_of_month(path, DateCache(), 2023, 5, photos=photos)] == [
        ["b.jpg", "sub/c.jpg"],
        ["a.jpg"],
    ]


def test_on_this_day_earlier_years_newest_first(tmp_path):
    from fotoviewer.services.timeline import on_this_day

    make_photo(tmp_path / "a.jpg", "2020:12:14 10:00:00")
    make_photo(tmp_path / "b.jpg", "2020:12:14 09:00:00")
    make_photo(tmp_path / "c.jpg", "2023:12:14 18:00:00")
    make_photo(tmp_path / "today.jpg", "2026:12:14 08:00:00")  # this year: not a memory
    make_photo(tmp_path / "other.jpg", "2023:12:15 08:00:00")
    make_photo(tmp_path / "2019.12 Advent" / "month_only.jpg")  # day unknown

    groups = on_this_day(str(tmp_path), DateCache(), date(2026, 12, 14))

    assert [(g["year"], g["years_ago"], g["photos"]) for g in groups] == [
        (2023, 3, ["c.jpg"]),
        (2020, 6, ["b.jpg", "a.jpg"]),
    ]
    assert groups[0]["day"] == date(2023, 12, 14)


def test_on_this_day_shows_leap_day_on_28_february(tmp_path):
    from fotoviewer.services.timeline import on_this_day

    make_photo(tmp_path / "leap.jpg", "2024:02:29 12:00:00")

    assert [g["photos"] for g in on_this_day(str(tmp_path), DateCache(), date(2025, 2, 28))] == [["leap.jpg"]]
    assert on_this_day(str(tmp_path), DateCache(), date(2028, 2, 28)) == []  # 2028 has its own 29th


def test_position_in_timeline():
    from datetime import datetime

    from fotoviewer.services.capture_dates import CaptureDate, PartialDate
    from fotoviewer.services.timeline import position

    assert position(CaptureDate(datetime(2023, 5, 2, 10), "exif", "high")) == {
        "year": 2023,
        "month": 5,
        "anchor": "day-2023-05-02",
    }
    year_only = CaptureDate(datetime(2007, 1, 1), "folder", "medium", PartialDate(2007))
    assert position(year_only) == {"year": 2007, "month": 0, "anchor": None}
