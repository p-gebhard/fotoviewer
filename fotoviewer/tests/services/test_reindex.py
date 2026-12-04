from unittest.mock import MagicMock

import numpy as np
from PIL import Image

from fotoviewer.services.reindex import run_reindex


def make_image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 4), color="red").save(path)


def test_run_reindex_completes_all_phases_and_updates_status(tmp_path):
    images_path = tmp_path / "library"
    index_dir = tmp_path / "indices"
    images_path.mkdir()
    index_dir.mkdir()
    make_image(images_path / "a.jpg")

    image_processor = MagicMock()
    image_processor.compute_image_features.return_value = np.array([[1.0, 0.0]])
    object_detector = MagicMock()
    object_detector.detect.return_value = []

    status = {"running": True, "phase": "idle", "error": None}

    run_reindex(str(images_path), str(index_dir), image_processor, object_detector, status)

    assert status["phase"] == "done"
    assert status["running"] is False
    assert status["error"] is None
    assert (index_dir / "image.npz").exists()
    assert (index_dir / "detections.npz").exists()


def test_run_reindex_records_error_and_clears_running_flag(tmp_path):
    status = {"running": True, "phase": "idle", "error": None}

    run_reindex(
        str(tmp_path / "does-not-exist"),
        str(tmp_path / "indices"),
        MagicMock(),
        MagicMock(),
        status,
    )

    assert status["phase"] == "error"
    assert status["running"] is False
    assert status["error"] is not None


def test_run_reindex_picks_up_files_added_after_a_recent_cache_population(tmp_path):
    images_path = tmp_path / "library"
    index_dir = tmp_path / "indices"
    images_path.mkdir()
    index_dir.mkdir()
    make_image(images_path / "a.jpg")

    from fotoviewer.services.image_files import find_image_paths

    find_image_paths(str(images_path))  # populate the TTL cache with just a.jpg
    make_image(images_path / "b.jpg")  # added after the cache was populated

    image_processor = MagicMock()
    image_processor.compute_image_features.return_value = np.array([[1.0, 0.0]])
    object_detector = MagicMock()
    object_detector.detect.return_value = []

    status = {"running": True, "phase": "idle", "error": None}
    run_reindex(str(images_path), str(index_dir), image_processor, object_detector, status)

    from fotoviewer.services.indexing.index import Index

    loaded = Index()
    loaded.load("image", str(index_dir / "image.npz"))
    assert loaded.num_features("image") == 2


def _mocks():
    image_processor = MagicMock()
    image_processor.model_name = "embed"
    image_processor.compute_image_features.return_value = np.array([[1.0, 0.0]])
    object_detector = MagicMock()
    object_detector.model_name = "detect"
    object_detector.threshold = 0.7
    object_detector.detect.return_value = []
    return image_processor, object_detector


def test_run_reindex_is_incremental_and_full_flag_reprocesses(tmp_path):
    images_path = tmp_path / "library"
    index_dir = tmp_path / "indices"
    index_dir.mkdir()
    make_image(images_path / "a.jpg")

    image_processor, object_detector = _mocks()
    run_reindex(str(images_path), str(index_dir), image_processor, object_detector, {"running": True})
    assert image_processor.compute_image_features.call_count == 1

    run_reindex(str(images_path), str(index_dir), image_processor, object_detector, {"running": True})
    assert image_processor.compute_image_features.call_count == 1

    run_reindex(str(images_path), str(index_dir), image_processor, object_detector, {"running": True}, full=True)
    assert image_processor.compute_image_features.call_count == 2


def test_run_reindex_writes_date_cache(tmp_path):
    images_path = tmp_path / "library"
    index_dir = tmp_path / "indices"
    index_dir.mkdir()
    make_image(images_path / "a.jpg")

    image_processor, object_detector = _mocks()
    run_reindex(str(images_path), str(index_dir), image_processor, object_detector, {"running": True})

    assert (index_dir / "dates.json").exists()


def test_run_reindex_waits_for_gpu_lock(tmp_path):
    import threading
    import time

    images_path = tmp_path / "library"
    make_image(images_path / "a.jpg")
    image_processor = MagicMock()
    image_processor.compute_image_features.return_value = np.array([[1.0, 0.0]])
    object_detector = MagicMock()
    object_detector.detect.return_value = []
    status = {"running": True, "phase": "starting", "error": None}
    lock = threading.Lock()
    lock.acquire()  # e.g. an AI tool is running

    thread = threading.Thread(
        target=run_reindex,
        args=(str(images_path), str(tmp_path / "indices"), image_processor, object_detector, status),
        kwargs={"gpu_lock": lock},
    )
    thread.start()
    deadline = time.time() + 5
    while status["phase"] != "waiting":
        assert time.time() < deadline
        time.sleep(0.01)
    image_processor.compute_image_features.assert_not_called()

    lock.release()
    thread.join(10)
    assert status["phase"] == "done", status
    assert not lock.locked()


def test_run_reindex_builds_face_index_when_analyzer_given(tmp_path):
    from fotoviewer.services.face_recognition import DetectedFace

    class Analyzer:
        def analyze(self, image):
            return [DetectedFace((1, 2, 3, 4), np.ones(128, dtype=np.float32) / np.sqrt(128))]

    images_path = tmp_path / "library"
    make_image(images_path / "a.jpg")
    image_processor = MagicMock()
    image_processor.compute_image_features.return_value = np.array([[1.0, 0.0]])
    object_detector = MagicMock()
    object_detector.detect.return_value = []
    status = {"running": True, "phase": "starting", "error": None}

    run_reindex(
        str(images_path), str(tmp_path / "indices"), image_processor, object_detector, status, face_analyzer=Analyzer()
    )

    assert status["phase"] == "done", status
    assert (tmp_path / "indices" / "faces.npz").exists()
