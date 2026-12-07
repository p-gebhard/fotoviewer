"""Timeline: the photo library grouped by year and month of the capture date (EXIF,
read via the date cache), plus the photos without a (readable) date."""

import os
from datetime import datetime
from itertools import groupby

from fotoviewer.services.date_cache import DateCache
from fotoviewer.services.image_files import ImageNotFoundError, find_image_paths

EXIF_DATE_FORMAT = "%Y:%m:%d %H:%M:%S"


def _parse(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.strptime(value.strip(), EXIF_DATE_FORMAT)
    except ValueError:
        return None


def dated_photos(
    images_path: str, date_cache: DateCache, include_hidden: bool = False
) -> tuple[list[tuple[datetime, str]], list[str]]:
    """Returns ([(capture time, relative path)] sorted by time, [undated paths] sorted)."""
    dated, undated = [], []
    for full_path in find_image_paths(images_path, include_hidden):
        relative_path = os.path.relpath(full_path, images_path)
        try:
            taken = _parse(date_cache.get(images_path, relative_path))
        except ImageNotFoundError:
            continue
        if taken is None:
            undated.append(relative_path)
        else:
            dated.append((taken, relative_path))
    date_cache.save()
    return sorted(dated), sorted(undated)


def timeline_overview(images_path: str, date_cache: DateCache, include_hidden: bool = False) -> dict:
    """Years (newest first), each with its months (newest first): photo count and the
    first photo of the month as cover."""
    dated, undated = dated_photos(images_path, date_cache, include_hidden)
    years = []
    for year, year_photos in groupby(reversed(dated), key=lambda item: item[0].year):
        year_photos = list(year_photos)
        months = []
        for month, month_photos in groupby(year_photos, key=lambda item: item[0].month):
            month_photos = list(month_photos)
            months.append({"month": month, "count": len(month_photos), "cover": month_photos[-1][1]})
        years.append({"year": year, "count": len(year_photos), "months": months})
    return {"years": years, "undated_count": len(undated), "total": len(dated) + len(undated)}


def photos_of_month(
    images_path: str, date_cache: DateCache, year: int, month: int, include_hidden: bool = False
) -> list[dict]:
    """Photos of a month grouped by day (oldest first): [{"day": date, "photos": [path]}]."""
    dated, _ = dated_photos(images_path, date_cache, include_hidden)
    in_month = [(taken, path) for taken, path in dated if taken.year == year and taken.month == month]
    return [
        {"day": day, "photos": [path for _, path in items]}
        for day, items in groupby(in_month, key=lambda item: item[0].date())
    ]


def undated_photos(images_path: str, date_cache: DateCache, include_hidden: bool = False) -> list[str]:
    return dated_photos(images_path, date_cache, include_hidden)[1]


def adjacent_months(overview: dict, year: int, month: int) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
    """(previous, next) month with photos, for navigating between months."""
    months = sorted((y["year"], m["month"]) for y in overview["years"] for m in y["months"])
    current = (year, month)
    earlier = [m for m in months if m < current]
    later = [m for m in months if m > current]
    return (earlier[-1] if earlier else None), (later[0] if later else None)
