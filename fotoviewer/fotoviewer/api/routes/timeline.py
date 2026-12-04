from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse

from fotoviewer.api.dependencies import get_date_cache_from_request, get_settings
from fotoviewer.core.config import Settings
from fotoviewer.services.date_cache import DateCache
from fotoviewer.services.timeline import adjacent_months, photos_of_month, timeline_overview, undated_photos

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
    with undated=true the photos without capture date."""
    context = {"active_page": "timeline", "view": "overview"}
    if undated:
        context.update(view="undated", photos=undated_photos(settings.images_path, date_cache))
    elif year is not None and month is not None:
        if not 1 <= month <= 12:
            raise HTTPException(status_code=404, detail="Month not found")
        overview = timeline_overview(settings.images_path, date_cache)
        previous, following = adjacent_months(overview, year, month)
        context.update(
            view="month",
            year=year,
            month=month,
            days=photos_of_month(settings.images_path, date_cache, year, month),
            previous=previous,
            following=following,
        )
    else:
        context.update(overview=timeline_overview(settings.images_path, date_cache))
    return request.app.state.templates.TemplateResponse(request, "timeline.html", context)
