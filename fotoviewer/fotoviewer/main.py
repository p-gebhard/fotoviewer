import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from fotoviewer.api.routes import (
    collection_import,
    detection,
    duplicates,
    enhance,
    images,
    individuals,
    metadata,
    pages,
    people,
    reindex,
    thumbnails,
    timeline,
    websocket,
)
from fotoviewer.core.config import Settings
from fotoviewer.core.device import torch_device
from fotoviewer.core.i18n import Translator
from fotoviewer.services import date_warming
from fotoviewer.services.date_cache import DATE_CACHE_FILENAME, DateCache
from fotoviewer.services.enhance import PhotoEnhancer
from fotoviewer.services.face_check import FaceChecker
from fotoviewer.services.face_recognition import FaceAnalyzer
from fotoviewer.services.identity import INDIVIDUALS_COLLECTION
from fotoviewer.services.image_processor import ImageProcessor
from fotoviewer.services.indexing.detection_indexer import DETECTIONS_COLLECTION
from fotoviewer.services.indexing.face_indexer import FACES_COLLECTION, FACES_INDEX_FILENAME
from fotoviewer.services.indexing.index import Index
from fotoviewer.services.indexing.indexer import IMAGE_COLLECTION
from fotoviewer.services.individuals_store import classify_unknown_entries, make_entries_upright
from fotoviewer.services.object_detector.object_detector import ObjectDetector
from fotoviewer.services.people import PEOPLE_FILENAME, PeopleService, PeopleStore
from fotoviewer.services.reindex import hide_excluded_entries
from fotoviewer.services.restoration import Restorer
from fotoviewer.services.tags import TagService
from fotoviewer.services.working_images import WORKING_DIRNAME, WorkingImages

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


def static_url(name: str) -> str:
    """URL of a static file with its modification time as version, so browsers fetch a
    changed CSS/JS file right away instead of using a cached copy."""
    return f"/static/{name}?v={int((STATIC_DIR / name).stat().st_mtime)}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = app.state.settings
    device = torch_device(settings)

    app.state.image_processor = ImageProcessor(settings.embedding_model_name, device)
    app.state.object_detector = ObjectDetector(device, settings.detection_model_name, settings.detection_threshold)
    app.state.image_index = Index()
    # Start with empty indices on a fresh install; they are built via the CLI or /sources.
    Path(settings.index_dir).mkdir(parents=True, exist_ok=True)
    app.state.image_index.load_or_create("image", str(Path(settings.index_dir) / "image.npz"))

    app.state.individuals_index = Index()
    app.state.individuals_index.load_or_create(
        INDIVIDUALS_COLLECTION, str(Path(settings.index_dir) / "individuals.npz")
    )

    # References saved on the stored (possibly EXIF-rotated) pixels are moved onto the
    # upright photo once, before their classes are looked up on the upright photo.
    converted = make_entries_upright(
        settings.index_dir,
        app.state.individuals_index,
        app.state.image_processor.compute_image_features,
        settings.images_path,
        settings.include_hidden,
    )
    if converted:
        print(f"Moved {converted} individual reference(s) onto the upright photo")

    # References saved before object classes were recorded get theirs once (a few seconds).
    classified = classify_unknown_entries(
        settings.index_dir,
        app.state.individuals_index,
        app.state.object_detector.detect,
        settings.images_path,
        settings.include_hidden,
    )
    if classified:
        print(f"Recorded the object class of {classified} individual reference(s)")

    app.state.detections_index = Index()
    app.state.detections_index.load_or_create(DETECTIONS_COLLECTION, str(Path(settings.index_dir) / "detections.npz"))

    working_images = WorkingImages(str(Path(settings.index_dir) / WORKING_DIRNAME))
    working_images.cleanup()
    app.state.photo_enhancer = PhotoEnhancer(device, working_images, include_hidden=settings.include_hidden)
    app.state.restorer = Restorer(device, settings.model_dir)
    app.state.faces_index = Index()
    app.state.faces_index.load_or_create(FACES_COLLECTION, str(Path(settings.index_dir) / FACES_INDEX_FILENAME))
    app.state.face_analyzer = FaceAnalyzer(settings.model_dir, face_checker=FaceChecker(app.state.image_processor))
    app.state.people_store = PeopleStore(str(Path(settings.index_dir) / PEOPLE_FILENAME))
    app.state.people_service = PeopleService(
        app.state.faces_index, app.state.people_store, settings.face_match_threshold, settings.face_human_threshold
    )

    app.state.tag_service = TagService(app.state.image_processor, app.state.image_index, settings.tag_threshold)

    app.state.date_cache = DateCache(
        str(Path(settings.index_dir) / DATE_CACHE_FILENAME), include_hidden=settings.include_hidden
    )
    for index, collection in (
        (app.state.image_index, IMAGE_COLLECTION),
        (app.state.detections_index, DETECTIONS_COLLECTION),
        (app.state.faces_index, FACES_COLLECTION),
    ):
        hide_excluded_entries(index, collection, settings.include_hidden)

    app.state.import_status = {"running": False, "phase": "idle", "error": None, "copy_result": None}
    app.state.reindex_status = {"running": False, "phase": "idle", "error": None}
    yield


def create_app(settings: Settings | None = None, lifespan=lifespan) -> FastAPI:
    settings = settings or Settings()

    app = FastAPI(lifespan=lifespan)
    app.state.settings = settings
    app.state.translator = Translator(settings.language)
    # Only one AI restoration job at a time — they need a lot of GPU memory.
    app.state.restore_status = {"running": False, "phase": "idle", "error": None, "result": None}
    app.state.restore_lock = threading.Lock()
    app.state.dates_status = date_warming.new_status()
    app.state.dates_lock = threading.Lock()
    # Shared by indexing, import and AI restoration jobs so they don't compete for GPU memory.
    app.state.gpu_lock = threading.Lock()
    app.state.templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
    app.state.templates.env.globals.update(
        t=app.state.translator,
        language=settings.language,
        js_messages=app.state.translator.js_messages(),
        static_url=static_url,
    )

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    app.include_router(pages.router)
    app.include_router(metadata.router)
    app.include_router(detection.router)
    app.include_router(individuals.router)
    app.include_router(duplicates.router)
    app.include_router(collection_import.router)
    app.include_router(reindex.router)
    app.include_router(thumbnails.router)
    app.include_router(images.router)
    app.include_router(enhance.router)
    app.include_router(people.router)
    app.include_router(timeline.router)
    app.include_router(websocket.router)
    return app


app = create_app()
