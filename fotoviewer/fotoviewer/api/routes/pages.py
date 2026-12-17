from urllib.parse import urlencode

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from fotoviewer.api.dependencies import (
    get_data_overview_dependency,
    get_duplicate_groups_dependency,
    get_folder_listing_or_404,
    get_folder_options_dependency,
    get_image_index_from_request,
    get_image_metadata_or_404,
    get_individuals_overview_dependency,
    get_library_filter_dependency,
)
from fotoviewer.api.routes.people import people_tabs
from fotoviewer.services.capture_dates import capture_date
from fotoviewer.services.image_files import ImageNotFoundError, folder_neighbours
from fotoviewer.services.indexing.index import Index
from fotoviewer.services.individuals_store import list_individuals
from fotoviewer.services.restoration import MAX_OUTPUT_MEGAPIXELS
from fotoviewer.services.timeline import position

router = APIRouter()


@router.get("/")
def start_page():
    """The timeline is the start page."""
    return RedirectResponse("/timeline")


@router.get("/search", response_class=HTMLResponse)
def search(
    request: Request,
    result: dict = Depends(get_library_filter_dependency),
    image_index: Index = Depends(get_image_index_from_request),
):
    """One search page: a text query, filters (person, individual, tag, folder, years, age)
    and the search by an example photo."""
    index_empty = not image_index.exists("image") or image_index.num_features("image") == 0
    return request.app.state.templates.TemplateResponse(
        request,
        "search.html",
        {
            "active_page": "search",
            "index_empty": index_empty,
            "active_filters": active_filters(result["selected"]),
            **result,
        },
    )


def active_filters(selected: dict) -> list[dict]:
    """The set search criteria, each with the URL of the same search without it (for the
    removable chips above the results)."""
    chosen = {key: value for key, value in selected.items() if value}
    return [
        {
            "key": key,
            "value": value,
            "remove_url": "/search"
            + (f"?{urlencode(rest)}" if (rest := {k: v for k, v in chosen.items() if k != key}) else ""),
        }
        for key, value in chosen.items()
    ]


def _capture_or_none(request: Request, path: str):
    settings = request.app.state.settings
    try:
        return capture_date(request.app.state.date_cache, settings.images_path, path)
    except ImageNotFoundError:
        return None


@router.get("/image", response_class=HTMLResponse)
def image_detail(request: Request, metadata: dict = Depends(get_image_metadata_or_404)):
    settings = request.app.state.settings
    capture = _capture_or_none(request, metadata["path"])
    previous, following = folder_neighbours(settings.images_path, metadata["path"], settings.include_hidden)
    return request.app.state.templates.TemplateResponse(
        request,
        "image_detail.html",
        {
            "metadata": metadata,
            "tags": request.app.state.tag_service.tags_of(metadata["path"]),
            "capture": capture,
            "timeline_position": position(capture) if capture else None,
            "folder_neighbours": {"previous": previous, "next": following},
            # Suggestions when tagging an individual or naming a face.
            "individual_names": [
                group["name"] for group in list_individuals(settings.index_dir, request.app.state.individuals_index)
            ],
            "person_names": request.app.state.people_store.person_names(),
            # Who is on the photo (named or recognized faces), shown in the title and info.
            "persons": sorted(
                {
                    face["name"]
                    for face in request.app.state.people_service.faces_in_photo(metadata["path"])
                    if face.get("name")
                }
            ),
            "restoration_tools": request.app.state.restorer.tool_overview(),
            "max_output_megapixels": MAX_OUTPUT_MEGAPIXELS,
        },
    )


@router.get("/folders", response_class=HTMLResponse)
def folders(request: Request, listing: dict = Depends(get_folder_listing_or_404)):
    return request.app.state.templates.TemplateResponse(
        request, "folders.html", {"active_page": "folders", "listing": listing}
    )


@router.get("/sources", response_class=HTMLResponse)
def sources(request: Request, overview: dict = Depends(get_data_overview_dependency)):
    return request.app.state.templates.TemplateResponse(
        request, "sources.html", {"active_page": "sources", "overview": overview}
    )


@router.get("/duplicates", response_class=HTMLResponse)
def duplicates(request: Request, groups: list = Depends(get_duplicate_groups_dependency)):
    return request.app.state.templates.TemplateResponse(
        request, "duplicates.html", {"active_page": "duplicates", "groups": groups}
    )


@router.get("/individuals", response_class=HTMLResponse)
def individuals(request: Request, groups: list = Depends(get_individuals_overview_dependency)):
    return request.app.state.templates.TemplateResponse(
        request,
        "individuals.html",
        {"active_page": "individuals", "groups": groups, "people_tabs": people_tabs(request, "individuals")},
    )


@router.get("/filter")
def library_filter(request: Request):
    """The filter page became part of the search page; old links keep working."""
    query = request.url.query
    return RedirectResponse("/search" + ("?" + query if query else ""))


@router.get("/import", response_class=HTMLResponse)
def import_page(request: Request, folder_options: list = Depends(get_folder_options_dependency)):
    return request.app.state.templates.TemplateResponse(
        request, "import.html", {"active_page": "import", "folder_options": folder_options}
    )
