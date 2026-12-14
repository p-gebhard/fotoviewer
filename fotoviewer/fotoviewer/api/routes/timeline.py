import os
from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse

from fotoviewer.api.dependencies import get_date_cache_from_request, get_settings
from fotoviewer.core.config import Settings
from fotoviewer.services.date_cache import DateCache
from fotoviewer.services.date_warming import dates_being_read
from fotoviewer.services.image_files import find_image_paths
from fotoviewer.services.timeline import (
    adjacent_months,
    dated_photos,
    day_anchor,
    on_this_day,
    photos_of_month,
    timeline_overview,
    undated_photos,
)

router = APIRouter()


@router.get("/timeline", response_class=HTMLResponse)
def timeline(
    request: Request,
    year: int | None = None,
    month: int | None = None,
    undated: bool = False,
    settings: Settings = Depends(get_settings),
    date_cache: DateCache = Depends(get_date_cache_from_request),
):
    """Overview of years and months; with year+month the photos of that month by day;
    with undated=true the photos without capture date. While the capture dates of many
    photos still have to be read, a progress page is shown instead."""
    if month is not None and not 0 <= month <= 12:  # 0 = unknown month (date known only to the year)
        raise HTTPException(status_code=404, detail="Month not found")

    images_path, include_hidden = settings.images_path, settings.include_hidden
    relative_paths = [os.path.relpath(p, images_path) for p in find_image_paths(images_path, include_hidden)]
    progress = dates_being_read(
        date_cache, images_path, relative_paths, request.app.state.dates_status, request.app.state.dates_lock
    )
    context = {"active_page": "timeline", "view": "overview"}
    if progress:
        context.update(view="loading", progress=progress)
    elif undated:
        context.update(view="undated", photos=undated_photos(images_path, date_cache, include_hidden))
    elif year is not None and month is not None:
        photos = dated_photos(images_path, date_cache, include_hidden)  # once, for both
        overview = timeline_overview(images_path, date_cache, include_hidden, photos)
        previous, following = adjacent_months(overview, year, month)
        context.update(
            view="month",
            year=year,
            month=month,
            days=photos_of_month(images_path, date_cache, year, month, include_hidden, photos),
            previous=previous,
            following=following,
            day_anchor=day_anchor,
        )
    else:
        photos = dated_photos(images_path, date_cache, include_hidden)
        context.update(
            overview=timeline_overview(images_path, date_cache, include_hidden, photos),
            on_this_day=on_this_day(images_path, date_cache, date.today(), include_hidden, photos),
        )
    return request.app.state.templates.TemplateResponse(request, "timeline.html", context)
