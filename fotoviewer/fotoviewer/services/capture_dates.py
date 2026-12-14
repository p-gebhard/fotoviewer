"""When a photo was taken, from the best available source, with its reliability.

Sources, in order:
1. EXIF capture date (exact to the second) — from the date cache.
2. A date in the file name, e.g. "IMG_20260630_142530.jpg" (exact to the day).
3. A date in a folder name, e.g. "2007.08.19 Canyoning", "2022.05 Sizilien" or "2013 Peru"
   (day, month or year); the innermost folder with a date wins.

Reliability:
- high:   EXIF date that agrees with the folder's year (or the folder has none).
- medium: date from the file or folder name only.
- low:    EXIF date that disagrees with the folder's year by more than a year — either the
          camera clock was wrong or the photo was filed into another year's folder. The
          EXIF date is kept, but nothing should be decided hard based on it.
"""

import re
from calendar import monthrange
from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path

from fotoviewer.services.date_cache import DateCache

EXIF_DATE_FORMAT = "%Y:%m:%d %H:%M:%S"
MIN_YEAR, MAX_YEAR = 1900, 2099
# A folder year more than this far from the EXIF year counts as a conflict.
CONFLICT_YEARS = 1

_FOLDER_DATE = re.compile(
    r"(?<!\d)(?P<year>19\d\d|20\d\d)"
    r"(?:[._-](?P<month>0?[1-9]|1[0-2])(?:[._-](?P<day>0?[1-9]|[12]\d|3[01]))?)?(?!\d)"
)
_FILE_DATE = re.compile(
    r"(?<!\d)(?P<year>19\d\d|20\d\d)[._-]?(?P<month>0[1-9]|1[0-2])[._-]?(?P<day>0[1-9]|[12]\d|3[01])(?!\d)"
)


@dataclass(frozen=True)
class PartialDate:
    """A date known to the year, month or day."""

    year: int
    month: int | None = None
    day: int | None = None

    def __post_init__(self) -> None:
        if not MIN_YEAR <= self.year <= MAX_YEAR or (self.day is not None and self.month is None):
            raise ValueError(f"invalid date: {self}")
        if self.month is not None and not 1 <= self.month <= 12:
            raise ValueError(f"invalid month: {self}")
        if self.day is not None:
            date(self.year, self.month, self.day)  # raises ValueError for e.g. 31.02.

    @classmethod
    def parse(cls, text: str) -> PartialDate:
        """Parses "YYYY", "YYYY-MM" or "YYYY-MM-DD". Raises ValueError."""
        match = re.fullmatch(r"(\d{4})(?:-(\d{1,2})(?:-(\d{1,2}))?)?", text.strip())
        if not match:
            raise ValueError(f"invalid date: {text!r}")
        year, month, day = (int(g) if g else None for g in match.groups())
        return cls(year, month, day)

    @property
    def precision(self) -> str:
        return "day" if self.day else "month" if self.month else "year"

    def first_day(self) -> date:
        return date(self.year, self.month or 1, self.day or 1)

    def last_day(self) -> date:
        if self.day:
            return date(self.year, self.month, self.day)
        if self.month:
            return date(self.year, self.month, monthrange(self.year, self.month)[1])
        return date(self.year, 12, 31)

    def iso(self) -> str:
        return "-".join(
            [f"{self.year:04d}"]
            + ([f"{self.month:02d}"] if self.month else [])
            + ([f"{self.day:02d}"] if self.day else [])
        )


@dataclass(frozen=True)
class CaptureDate:
    """When a photo was taken. `taken` is exact for EXIF dates; for dates from names it is
    the first possible day and `partial` says how precise the date is."""

    taken: datetime
    source: str  # "exif", "filename" or "folder"
    reliability: str  # "high", "medium" or "low"
    partial: PartialDate | None = None
    folder_year: int | None = None  # the conflicting folder year, if reliability is low

    @property
    def precision(self) -> str:
        return "time" if self.partial is None else self.partial.precision

    def first_day(self) -> date:
        return self.taken.date() if self.partial is None else self.partial.first_day()

    def last_day(self) -> date:
        return self.taken.date() if self.partial is None else self.partial.last_day()


def _partial(match: re.Match | None) -> PartialDate | None:
    if not match:
        return None
    try:
        return PartialDate(*(int(match[g]) if match[g] else None for g in ("year", "month", "day")))
    except ValueError:
        return None


def date_from_filename(relative_path: str) -> PartialDate | None:
    return _partial(_FILE_DATE.search(Path(relative_path).stem))


def date_from_folders(relative_path: str) -> PartialDate | None:
    """Date of the innermost folder whose name contains one."""
    for folder in reversed(Path(relative_path).parent.parts):
        found = _partial(_FOLDER_DATE.search(folder))
        if found:
            return found
    return None


def parse_exif_date(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        taken = datetime.strptime(value.strip(), EXIF_DATE_FORMAT)
    except ValueError:
        return None
    return taken if MIN_YEAR <= taken.year <= MAX_YEAR else None


@lru_cache(maxsize=1 << 17)
def resolve_capture_date(relative_path: str, exif_value: str | None) -> CaptureDate | None:
    """The capture date of a photo from its EXIF date string and its path. Cached: the
    timeline asks for every photo of the library on each page."""
    folder = date_from_folders(relative_path)
    exif = parse_exif_date(exif_value)
    if exif:
        if folder and abs(folder.year - exif.year) > CONFLICT_YEARS:
            return CaptureDate(exif, "exif", "low", folder_year=folder.year)
        return CaptureDate(exif, "exif", "high")
    for source, partial in (("filename", date_from_filename(relative_path)), ("folder", folder)):
        if partial:
            return CaptureDate(datetime.combine(partial.first_day(), datetime.min.time()), source, "medium", partial)
    return None


def capture_date(date_cache: DateCache, images_path: str, relative_path: str) -> CaptureDate | None:
    """Capture date of a library photo (EXIF via the date cache). Raises ImageNotFoundError."""
    return resolve_capture_date(relative_path, date_cache.get(images_path, relative_path))


def age_in_days(birth: PartialDate, taken: CaptureDate) -> tuple[int, int]:
    """(Youngest, oldest) possible age in days on the photo, given that both dates may be
    known only to the month or year. Negative values mean before the birth date."""
    return (taken.first_day() - birth.last_day()).days, (taken.last_day() - birth.first_day()).days


# An age is shown as approximate when the possible range is wider than this.
APPROXIMATE_AGE_DAYS = 62


def describe_age(birth: PartialDate, taken: CaptureDate | None) -> dict | None:
    """{"years", "months", "approx", "before_birth"} for display, or None without a date."""
    if taken is None:
        return None
    youngest, oldest = age_in_days(birth, taken)
    if oldest < 0:
        return {"years": 0, "months": 0, "approx": False, "before_birth": True}
    middle = max(0, (youngest + oldest) // 2)
    years, months = divmod(int(middle / 30.4375), 12)
    return {
        "years": years,
        "months": months,
        "approx": oldest - youngest > APPROXIMATE_AGE_DAYS,
        "before_birth": False,
    }
