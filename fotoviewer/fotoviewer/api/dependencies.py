from fastapi import Depends, Request, WebSocket

from fotoviewer.api.errors import not_found_as_http_404
from fotoviewer.core.config import Settings
from fotoviewer.services.ages import filter_by_age
from fotoviewer.services.data_sources import get_data_overview
from fotoviewer.services.date_cache import DateCache
from fotoviewer.services.date_warming import dates_being_read
from fotoviewer.services.duplicates import find_duplicate_groups
from fotoviewer.services.enhance import PhotoEnhancer
from fotoviewer.services.folder_browser import list_folder
from fotoviewer.services.image_detection import detect_objects_in_file
from fotoviewer.services.image_metadata import get_image_metadata
from fotoviewer.services.image_processor import ImageProcessor
from fotoviewer.services.indexing.detection_indexer import DETECTIONS_COLLECTION
from fotoviewer.services.indexing.index import Index
from fotoviewer.services.individuals_store import list_individuals
from fotoviewer.services.library_filter import filter_library, list_folder_options
from fotoviewer.services.object_detector.object_detector import ObjectDetector
from fotoviewer.services.people import PeopleService
from fotoviewer.services.search import rank_by_text
from fotoviewer.services.tags import TagService


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_image_processor(websocket: WebSocket) -> ImageProcessor:
    return websocket.app.state.image_processor


def get_object_detector(websocket: WebSocket) -> ObjectDetector:
    return websocket.app.state.object_detector


def get_image_index(websocket: WebSocket) -> Index:
    return websocket.app.state.image_index


def get_individuals_index(websocket: WebSocket) -> Index:
    return websocket.app.state.individuals_index


def get_object_detector_from_request(request: Request) -> ObjectDetector:
    return request.app.state.object_detector


def get_image_processor_from_request(request: Request) -> ImageProcessor:
    return request.app.state.image_processor


def get_individuals_index_from_request(request: Request) -> Index:
    return request.app.state.individuals_index


def get_image_index_from_request(request: Request) -> Index:
    return request.app.state.image_index


def get_detections_index_from_request(request: Request) -> Index:
    return request.app.state.detections_index


def get_date_cache_from_request(request: Request) -> DateCache:
    return request.app.state.date_cache


def get_photo_enhancer_from_request(request: Request) -> PhotoEnhancer:
    return request.app.state.photo_enhancer


def get_people_service_from_request(request: Request) -> PeopleService:
    return request.app.state.people_service


def get_tag_service_from_request(request: Request) -> TagService:
    return request.app.state.tag_service


def get_image_metadata_or_404(path: str, settings: Settings = Depends(get_settings)) -> dict:
    with not_found_as_http_404("Image not found"):
        return get_image_metadata(settings.images_path, path, settings.include_hidden)


def get_image_detections_or_404(
    path: str,
    settings: Settings = Depends(get_settings),
    object_detector: ObjectDetector = Depends(get_object_detector_from_request),
    image_processor: ImageProcessor = Depends(get_image_processor_from_request),
    individuals_index: Index = Depends(get_individuals_index_from_request),
) -> dict:
    with not_found_as_http_404("Image not found"):
        return detect_objects_in_file(
            object_detector,
            image_processor,
            individuals_index,
            settings.images_path,
            path,
            settings.identity_match_threshold,
            settings.include_hidden,
        )


def get_folder_listing_or_404(path: str = "", settings: Settings = Depends(get_settings)) -> dict:
    with not_found_as_http_404("Folder not found"):
        return list_folder(settings.images_path, path, settings.include_hidden)


def get_folder_options_dependency(
    image_index: Index = Depends(get_image_index_from_request),
) -> list:
    return list_folder_options(image_index)


def get_data_overview_dependency(
    settings: Settings = Depends(get_settings),
    image_index: Index = Depends(get_image_index_from_request),
    individuals_index: Index = Depends(get_individuals_index_from_request),
    detections_index: Index = Depends(get_detections_index_from_request),
    people_service: PeopleService = Depends(get_people_service_from_request),
) -> dict:
    return get_data_overview(
        settings,
        image_index,
        individuals_index,
        detections_index,
        people_service.faces_index,
        people_service.store,
    )


def get_duplicate_groups_dependency(
    settings: Settings = Depends(get_settings),
    image_index: Index = Depends(get_image_index_from_request),
) -> list:
    return find_duplicate_groups(image_index, settings.duplicate_match_threshold, settings.images_path)


def get_individuals_overview_dependency(
    settings: Settings = Depends(get_settings),
    individuals_index: Index = Depends(get_individuals_index_from_request),
) -> list:
    return list_individuals(settings.index_dir, individuals_index)


def get_library_filter_dependency(
    request: Request,
    folder: str = "",
    individual: str = "",
    person: str = "",
    tag: str = "",
    q: str = "",
    year_from: str = "",
    year_to: str = "",
    age_from: str = "",
    age_to: str = "",
    settings: Settings = Depends(get_settings),
    image_index: Index = Depends(get_image_index_from_request),
    individuals_index: Index = Depends(get_individuals_index_from_request),
    detections_index: Index = Depends(get_detections_index_from_request),
    date_cache: DateCache = Depends(get_date_cache_from_request),
    people_service: PeopleService = Depends(get_people_service_from_request),
    tag_service: TagService = Depends(get_tag_service_from_request),
    image_processor: ImageProcessor = Depends(get_image_processor_from_request),
) -> dict:
    parsed_year_from = int(year_from) if year_from.strip().isdigit() else None
    parsed_year_to = int(year_to) if year_to.strip().isdigit() else None
    # Without a query or a filter the search page shows nothing yet, instead of listing
    # the whole library (thousands of thumbnails).
    has_criteria = any(
        value.strip() for value in (folder, individual, person, tag, q, year_from, year_to, age_from, age_to)
    )

    # A year range needs the capture date of every indexed photo; read them in the
    # background first if many are missing, instead of blocking the request for minutes.
    dates_progress = None
    if parsed_year_from is not None or parsed_year_to is not None:
        indexed = [str(f) for f in image_index.files("image")] if image_index.exists("image") else []
        dates_progress = dates_being_read(
            date_cache, settings.images_path, indexed, request.app.state.dates_status, request.app.state.dates_lock
        )

    files = (
        []
        if dates_progress or not has_criteria
        else filter_library(
            image_index,
            individuals_index,
            detections_index,
            settings.images_path,
            settings.identity_match_threshold,
            folder=folder or None,
            individual=individual or None,
            year_from=parsed_year_from,
            year_to=parsed_year_to,
            date_cache=date_cache,
            person=person or None,
            people_service=people_service,
            tag=tag or None,
            tag_service=tag_service,
        )
    )
    # Age of the selected person on the photo (needs the person's birth date).
    parsed_age_from = int(age_from) if age_from.strip().isdigit() else None
    parsed_age_to = int(age_to) if age_to.strip().isdigit() else None
    age_active = parsed_age_from is not None or parsed_age_to is not None
    birth = people_service.store.birth_date(person) if person else None
    if age_active and birth and not dates_progress:
        files = filter_by_age(files, birth, date_cache, settings.images_path, parsed_age_from, parsed_age_to)

    # Combined search: the filters narrow the photos down, the text ranks what is left.
    query = q.strip()
    if query and files:
        files = [r["file"] for r in rank_by_text(image_processor, image_index, query, files)]

    return {
        "files": files,
        "has_criteria": has_criteria,
        "dates_progress": dates_progress,
        "folder_options": list_folder_options(image_index),
        "individual_options": [group["name"] for group in list_individuals(settings.index_dir, individuals_index)],
        "person_options": people_service.store.person_names(),
        "tag_options": tag_service.tag_counts(),
        "faces_indexed": people_service.is_indexed(),
        "detections_indexed": detections_index.exists(DETECTIONS_COLLECTION)
        and detections_index.num_features(DETECTIONS_COLLECTION) > 0,
        "selected": {
            "folder": folder,
            "individual": individual,
            "person": person,
            "tag": tag,
            "q": query,
            "year_from": year_from,
            "year_to": year_to,
            "age_from": age_from,
            "age_to": age_to,
        },
        # An age range without a person, or for a person without birth date, is ignored.
        "age_ignored": age_active and not birth,
    }
