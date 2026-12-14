import os
import threading
from collections.abc import Callable
from pathlib import Path

from fotoviewer.services.date_cache import DATE_CACHE_FILENAME, DateCache
from fotoviewer.services.face_recognition import FaceAnalyzer
from fotoviewer.services.gpu import exclusive_gpu
from fotoviewer.services.image_files import find_image_paths, invalidate, is_excluded
from fotoviewer.services.image_processor import ImageProcessor
from fotoviewer.services.indexing.detection_indexer import (
    DETECTION_DRAFT_SIZE,
    DETECTIONS_COLLECTION,
    DETECTIONS_INDEX_FILENAME,
    DetectionIndexer,
)
from fotoviewer.services.indexing.face_indexer import FACES_COLLECTION, FACES_INDEX_FILENAME, FaceIndexer
from fotoviewer.services.indexing.index import Index
from fotoviewer.services.indexing.indexer import IMAGE_COLLECTION, IMAGE_DRAFT_SIZE, IMAGE_INDEX_FILENAME, Indexer
from fotoviewer.services.object_detector.object_detector import ObjectDetector


def image_model_key(image_processor: ImageProcessor) -> str:
    # Includes the decoding size: embeddings of differently decoded photos must not be mixed;
    # "upright" marks indices of photos turned by their EXIF orientation.
    return f"{image_processor.model_name}|draft{IMAGE_DRAFT_SIZE}|upright"


def detection_model_key(object_detector: ObjectDetector, image_processor: ImageProcessor) -> str:
    # Detection entries depend on the detector, its score threshold and the crop embedding
    # model; "classes" marks indices that store each detection's object class, "upright"
    # those detected on the photo turned by its EXIF orientation.
    return (
        f"{object_detector.model_name}|{object_detector.threshold}|{image_processor.model_name}"
        f"|draft{DETECTION_DRAFT_SIZE}|classes|upright"
    )


def warm_date_cache(
    images_path: str,
    date_cache: DateCache,
    include_hidden: bool = False,
    on_progress: Callable[[int, int], None] | None = None,
) -> None:
    relative_paths = [os.path.relpath(p, images_path) for p in find_image_paths(images_path, include_hidden)]
    date_cache.prune(set(relative_paths))
    date_cache.warm(images_path, relative_paths, on_progress)
    date_cache.save()


def run_indexers(
    images_path: str,
    index_dir: str,
    image_processor: ImageProcessor,
    object_detector: ObjectDetector,
    status: dict,
    full: bool = False,
    date_cache: DateCache | None = None,
    gpu_lock: threading.Lock | None = None,
    face_analyzer: FaceAnalyzer | None = None,
    include_hidden: bool = False,
) -> None:
    def on_progress(done: int, total: int) -> None:
        status["progress"] = {"done": done, "total": total}

    with exclusive_gpu(gpu_lock, status):
        status["phase"] = "indexing_images"
        Indexer(image_processor.compute_image_features, image_model_key(image_processor)).index_folder(
            images_path, index_dir, full=full, on_progress=on_progress, include_hidden=include_hidden
        )

        status["phase"] = "indexing_detections"
        DetectionIndexer(
            object_detector, image_processor, detection_model_key(object_detector, image_processor)
        ).index_folder(images_path, index_dir, full=full, on_progress=on_progress, include_hidden=include_hidden)

        # Face detection/recognition run on the CPU, the check whether a face is human
        # (SigLIP2) on the GPU.
        if face_analyzer is not None:
            status["phase"] = "indexing_faces"
            FaceIndexer(face_analyzer).index_folder(
                images_path, index_dir, full=full, on_progress=on_progress, include_hidden=include_hidden
            )

    # Capture dates need no GPU.
    status["phase"] = "indexing_dates"
    status.pop("progress", None)
    warm_date_cache(
        images_path,
        date_cache or DateCache(os.path.join(index_dir, DATE_CACHE_FILENAME), include_hidden=include_hidden),
        include_hidden,
        on_progress,
    )


def hide_excluded_entries(index: Index, collection: str, include_hidden: bool = False) -> None:
    """Drops entries of excluded files (hidden ones unless include_hidden, see
    image_files.is_excluded) from a loaded index. Such entries exist only if the index was
    built with include_hidden and the setting was switched off since; the next indexing
    run removes them from the files as well."""
    if not index.exists(collection):
        return
    excluded = {str(f) for f in index.files(collection) if is_excluded(str(f), include_hidden)}
    if excluded:
        index.remove_entries(collection, excluded)


def reload_indices(app_state, index_dir: str) -> None:
    # load_or_create: a failed first run may not have written the files yet.
    app_state.image_index.load_or_create(IMAGE_COLLECTION, str(Path(index_dir) / IMAGE_INDEX_FILENAME))
    app_state.detections_index.load_or_create(DETECTIONS_COLLECTION, str(Path(index_dir) / DETECTIONS_INDEX_FILENAME))
    app_state.faces_index.load_or_create(FACES_COLLECTION, str(Path(index_dir) / FACES_INDEX_FILENAME))
    settings = getattr(app_state, "settings", None)
    include_hidden = settings.include_hidden if settings else False
    hide_excluded_entries(app_state.image_index, IMAGE_COLLECTION, include_hidden)
    hide_excluded_entries(app_state.detections_index, DETECTIONS_COLLECTION, include_hidden)
    hide_excluded_entries(app_state.faces_index, FACES_COLLECTION, include_hidden)


def run_reindex(
    images_path: str,
    index_dir: str,
    image_processor: ImageProcessor,
    object_detector: ObjectDetector,
    status: dict,
    full: bool = False,
    date_cache: DateCache | None = None,
    gpu_lock: threading.Lock | None = None,
    face_analyzer: FaceAnalyzer | None = None,
    include_hidden: bool = False,
) -> None:
    try:
        invalidate(images_path)
        run_indexers(
            images_path,
            index_dir,
            image_processor,
            object_detector,
            status,
            full=full,
            date_cache=date_cache,
            gpu_lock=gpu_lock,
            face_analyzer=face_analyzer,
            include_hidden=include_hidden,
        )
        status["phase"] = "done"
    except Exception as e:
        status["error"] = str(e)
        status["phase"] = "error"
    finally:
        status["running"] = False
