from datetime import date, datetime

import pytest

from fotoviewer.services.capture_dates import (
    PartialDate,
    age_in_days,
    date_from_filename,
    date_from_folders,
    describe_age,
    resolve_capture_date,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [("2019", (2019, None, None)), ("2019-5", (2019, 5, None)), ("2019-05-03", (2019, 5, 3))],
)
def test_partial_date_parse(text, expected):
    parsed = PartialDate.parse(text)
    assert (parsed.year, parsed.month, parsed.day) == expected


@pytest.mark.parametrize("text", ["", "19", "2019-13", "2019-02-30", "2019/05/03", "abcd", "1850"])
def test_partial_date_parse_rejects_invalid(text):
    with pytest.raises(ValueError):
        PartialDate.parse(text)


def test_partial_date_range_and_iso():
    assert PartialDate(2024).first_day() == date(2024, 1, 1) and PartialDate(2024).last_day() == date(2024, 12, 31)
    assert PartialDate(2024, 2).last_day() == date(2024, 2, 29)
    assert PartialDate(2024, 2, 3).iso() == "2024-02-03" and PartialDate(2024, 2).iso() == "2024-02"


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("2007.08.19 Canyoning/290.jpg", PartialDate(2007, 8, 19)),
        ("2022.05 Sizilien/IMG_5834.JPG", PartialDate(2022, 5)),
        ("2013 Peru/101MSDCF/DSC1.JPG", PartialDate(2013)),  # innermost folder with a date
        ("2026 Schwanger/Organscreening/18755.jpg", PartialDate(2026)),
        ("Urlaub 2019/a.jpg", PartialDate(2019)),
        ("misc/a.jpg", None),
        ("2019/2021.03 Ostern/a.jpg", PartialDate(2021, 3)),
    ],
)
def test_date_from_folders(path, expected):
    assert date_from_folders(path) == expected


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("x/IMG_20260630_4_2_49.jpg", PartialDate(2026, 6, 30)),
        ("x/2003_0830_215802AA.JPG", PartialDate(2003, 8, 30)),
        ("x/PXL_20231231_120000.jpg", PartialDate(2023, 12, 31)),
        ("x/18755.jpg", None),
        ("x/IMG_20261340.jpg", None),  # invalid month
    ],
)
def test_date_from_filename(path, expected):
    assert date_from_filename(path) == expected


def test_exif_date_is_reliable_when_folder_agrees():
    taken = resolve_capture_date("2008.04.26 Party/a.jpg", "2008:04:26 20:15:00")
    assert taken.source == "exif" and taken.reliability == "high" and taken.precision == "time"
    assert taken.taken == datetime(2008, 4, 26, 20, 15)


def test_exif_date_conflicting_with_folder_is_kept_but_unreliable():
    taken = resolve_capture_date("2013 Peru/101MSDCF/a.jpg", "2011:01:01 10:00:00")
    assert taken.source == "exif" and taken.reliability == "low" and taken.folder_year == 2013
    assert taken.taken.year == 2011


def test_falls_back_to_file_name_then_folder():
    from_name = resolve_capture_date("2026 Schwanger/IMG_20260630_1.jpg", None)
    assert from_name.source == "filename" and from_name.precision == "day" and from_name.reliability == "medium"
    from_folder = resolve_capture_date("2007.08.19 Canyoning/290.jpg", "not a date")
    assert from_folder.source == "folder" and from_folder.taken == datetime(2007, 8, 19)
    assert resolve_capture_date("misc/a.jpg", None) is None


def test_age_ranges_with_partial_dates():
    exact = resolve_capture_date("a.jpg", "2020:05:01 00:00:00")
    assert age_in_days(PartialDate(2019, 5, 1), exact) == (366, 366)
    youngest, oldest = age_in_days(PartialDate(2019), exact)
    assert (
        youngest == (date(2020, 5, 1) - date(2019, 12, 31)).days
        and oldest == (date(2020, 5, 1) - date(2019, 1, 1)).days
    )


def test_describe_age():
    exact = resolve_capture_date("a.jpg", "2020:09:15 00:00:00")
    assert describe_age(PartialDate(2019, 5, 1), exact) == {
        "years": 1,
        "months": 4,
        "approx": False,
        "before_birth": False,
    }
    assert describe_age(PartialDate(2019), exact)["approx"] is True
    assert describe_age(PartialDate(2021, 1, 1), exact)["before_birth"] is True
    assert describe_age(PartialDate(2019), None) is None
