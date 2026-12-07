import os
import shutil
import threading
from pathlib import Path

from fotoviewer.services.date_cache import DateCache
from fotoviewer.services.image_files import find_image_paths, invalidate
from fotoviewer.services.image_processor import ImageProcessor
from fotoviewer.services.object_detector.object_detector import ObjectDetector
from fotoviewer.services.reindex import run_indexers


def copy_collection(source_path: str, destination_dir: Path, include_hidden: bool = False) -> dict:
    if not os.path.isdir(source_path):
        raise ValueError(f"Folder {source_path} does not exist")

    source_files = find_image_paths(source_path, include_hidden)

    copied = 0
    skipped = 0
    for full_source in source_files:
        rel = os.path.relpath(full_source, source_path)
        dest = destination_dir / rel
        if dest.exists() and dest.stat().st_size == os.path.getsize(full_source):
            skipped += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(full_source, dest)
        copied += 1

    return {"copied": copied, "skipped": skipped, "total": len(source_files)}


def run_import(
    source_path: str,
    destination_dir: Path,
    images_path: str,
    index_dir: str,
    image_processor: ImageProcessor,
    object_detector: ObjectDetector,
    status: dict,
    date_cache: DateCache | None = None,
    gpu_lock: threading.Lock | None = None,
    face_analyzer=None,
    include_hidden: bool = False,
) -> None:
    try:
        status["phase"] = "copying"
        status["copy_result"] = copy_collection(source_path, destination_dir, include_hidden)

        invalidate(images_path)

        run_indexers(
            images_path,
            index_dir,
            image_processor,
            object_detector,
            status,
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
