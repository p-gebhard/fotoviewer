"""Age of people on photos: birth date (PeopleStore) + capture date (capture_dates).

Both dates may be known only to the month or year; ages then become ranges, which are
shown as approximate and used generously when filtering (a photo matches an age range if
the person's possible age on it overlaps that range).
"""

from fotoviewer.services.capture_dates import PartialDate, age_in_days, capture_date, describe_age
from fotoviewer.services.date_cache import DateCache
from fotoviewer.services.image_files import ImageNotFoundError
from fotoviewer.services.people import PeopleService

DAYS_PER_YEAR = 365.25
BEFORE_BIRTH = "before_birth"
UNKNOWN = "unknown"


def _capture(date_cache: DateCache, images_path: str, path: str):
    try:
        return capture_date(date_cache, images_path, path)
    except ImageNotFoundError:
        return None


def age_on_photo(birth: PartialDate | None, date_cache: DateCache, images_path: str, path: str) -> dict | None:
    """See capture_dates.describe_age; None without birth date or capture date."""
    if birth is None:
        return None
    return describe_age(birth, _capture(date_cache, images_path, path))


def photos_by_age(
    people: PeopleService, date_cache: DateCache, images_path: str, name: str, birth: PartialDate
) -> list[dict]:
    """A person's photos grouped by completed years of age (youngest first), then photos
    taken before the birth date (e.g. pregnancy), then those without a capture date:
    [{"group": years | "before_birth" | "unknown", "photos": [path], "approx": bool}]."""
    groups: dict = {}
    for path in people.photos_of_person(name):
        age = age_on_photo(birth, date_cache, images_path, path)
        key = UNKNOWN if age is None else BEFORE_BIRTH if age["before_birth"] else age["years"]
        group = groups.setdefault(key, {"group": key, "photos": [], "approx": False})
        group["photos"].append(path)
        group["approx"] = group["approx"] or bool(age and age["approx"])

    def order(group: dict) -> tuple:
        key = group["group"]
        return (0, key) if isinstance(key, int) else (1, 0) if key == BEFORE_BIRTH else (2, 0)

    return sorted(groups.values(), key=order)


def filter_by_age(
    paths: list[str],
    birth: PartialDate,
    date_cache: DateCache,
    images_path: str,
    age_from: int | None,
    age_to: int | None,
) -> list[str]:
    """Photos on which the person's possible age overlaps [age_from, age_to] years
    (both inclusive, i.e. "from 1 to 2" means from the first to the third birthday)."""
    low = age_from * DAYS_PER_YEAR if age_from is not None else float("-inf")
    high = (age_to + 1) * DAYS_PER_YEAR if age_to is not None else float("inf")
    result = []
    for path in paths:
        taken = _capture(date_cache, images_path, path)
        if taken is None:
            continue
        youngest, oldest = age_in_days(birth, taken)
        if oldest >= max(low, 0) and youngest < high:
            result.append(path)
    return result
