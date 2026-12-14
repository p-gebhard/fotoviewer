"""Timeline: the photo library grouped by year and month of capture (see capture_dates:
EXIF date, else a date in the file or folder name), plus the photos without any date.

Photos whose date is known only to the year are listed under month 0 ("unknown month") of
that year; photos known only to the month are listed under day None ("unknown day").
"""

import calendar
import os
from datetime import date
from itertools import groupby

from fotoviewer.services.capture_dates import CaptureDate, resolve_capture_date
from fotoviewer.services.date_cache import DateCache
from fotoviewer.services.image_files import ImageNotFoundError, find_image_paths

UNKNOWN_MONTH = 0


def _month(taken: CaptureDate) -> int:
    return UNKNOWN_MONTH if taken.precision == "year" else taken.taken.month


def _day(taken: CaptureDate):
    return taken.taken.date() if taken.precision in ("day", "time") else None


def dated_photos(
    images_path: str, date_cache: DateCache, include_hidden: bool = False
) -> tuple[list[tuple[CaptureDate, str]], list[str]]:
    """Returns ([(capture date, relative path)] oldest first, [undated paths] sorted)."""
    dated, undated = [], []
    for full_path in find_image_paths(images_path, include_hidden):
        relative_path = os.path.relpath(full_path, images_path)
        try:
            taken = resolve_capture_date(relative_path, date_cache.get_listed(images_path, full_path))
        except ImageNotFoundError:  # deleted since it was listed
            continue
        if taken is None:
            undated.append(relative_path)
        else:
            dated.append((taken, relative_path))
    date_cache.save()
    dated.sort(key=lambda item: (item[0].taken, item[1]))
    return dated, sorted(undated)


Photos = tuple[list[tuple[CaptureDate, str]], list[str]]


def timeline_overview(
    images_path: str, date_cache: DateCache, include_hidden: bool = False, photos: Photos | None = None
) -> dict:
    """Years (newest first), each with its months (newest first, unknown month last): photo
    count and the first photo of the month as cover. photos: the result of dated_photos,
    if the caller already has it (it is the expensive part)."""
    dated, undated = photos or dated_photos(images_path, date_cache, include_hidden)
    years = []
    for year, year_photos in groupby(reversed(dated), key=lambda item: item[0].taken.year):
        year_photos = sorted(year_photos, key=lambda item: (_month(item[0]) == UNKNOWN_MONTH, -_month(item[0])))
        months = []
        for month, month_photos in groupby(year_photos, key=lambda item: _month(item[0])):
            month_photos = list(month_photos)
            months.append({"month": month, "count": len(month_photos), "cover": month_photos[-1][1]})
        years.append({"year": year, "count": len(year_photos), "months": months})
    return {"years": years, "undated_count": len(undated), "total": len(dated) + len(undated)}


def photos_of_month(
    images_path: str,
    date_cache: DateCache,
    year: int,
    month: int,
    include_hidden: bool = False,
    photos: Photos | None = None,
) -> list[dict]:
    """Photos of a month (or of a year's unknown month) grouped by day, oldest first;
    photos without a known day come last under day None: [{"day": date | None, "photos"}].
    photos: as in timeline_overview."""
    dated, _ = photos or dated_photos(images_path, date_cache, include_hidden)
    in_month = [(t, p) for t, p in dated if t.taken.year == year and _month(t) == month]
    in_month.sort(key=lambda item: (_day(item[0]) is None, item[0].taken, item[1]))
    return [
        {"day": day, "photos": [path for _, path in items]}
        for day, items in groupby(in_month, key=lambda item: _day(item[0]))
    ]


def undated_photos(images_path: str, date_cache: DateCache, include_hidden: bool = False) -> list[str]:
    return dated_photos(images_path, date_cache, include_hidden)[1]


def position(taken: CaptureDate) -> dict:
    """Where a photo is listed in the timeline: year, month (0 = unknown) and the day
    anchor within the month page (None if the day is unknown)."""
    day = _day(taken)
    return {"year": taken.taken.year, "month": _month(taken), "anchor": day_anchor(day) if day else None}


def day_anchor(day: date) -> str:
    return f"day-{day.isoformat()}"


def _same_day_of_year(day: date, today: date) -> bool:
    if (day.month, day.day) == (today.month, today.day):
        return True
    # Photos of 29 February show up on 28 February in years without one.
    return (day.month, day.day) == (2, 29) and (today.month, today.day) == (2, 28) and not calendar.isleap(today.year)


def on_this_day(
    images_path: str, date_cache: DateCache, today: date, include_hidden: bool = False, photos: Photos | None = None
) -> list[dict]:
    """Photos taken on today's day and month in earlier years, newest year first:
    [{"year", "years_ago", "day", "photos"}]. Only photos whose day is known count.
    photos: as in timeline_overview."""
    dated, _ = photos or dated_photos(images_path, date_cache, include_hidden)
    matches = [
        (taken.taken, path)
        for taken, path in dated
        if (day := _day(taken)) is not None and day.year < today.year and _same_day_of_year(day, today)
    ]
    matches.sort(key=lambda item: (-item[0].year, item[0], item[1]))
    return [
        {"year": year, "years_ago": today.year - year, "day": items[0][0].date(), "photos": [p for _, p in items]}
        for year, items in ((year, list(group)) for year, group in groupby(matches, key=lambda item: item[0].year))
    ]


def adjacent_months(overview: dict, year: int, month: int) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
    """(previous, next) month with photos, for navigating between months. The unknown month
    of a year counts as coming after its December."""

    def order(item: tuple[int, int]) -> tuple[int, int]:
        return item[0], 13 if item[1] == UNKNOWN_MONTH else item[1]

    months = sorted(((y["year"], m["month"]) for y in overview["years"] for m in y["months"]), key=order)
    current = order((year, month))
    earlier = [m for m in months if order(m) < current]
    later = [m for m in months if order(m) > current]
    return (earlier[-1] if earlier else None), (later[0] if later else None)
