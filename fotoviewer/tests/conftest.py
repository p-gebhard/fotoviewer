from contextlib import asynccontextmanager
from unittest.mock import MagicMock

import pytest
from starlette.testclient import TestClient

from fotoviewer.core.config import Settings
from fotoviewer.main import create_app
from fotoviewer.services.date_cache import DateCache
from fotoviewer.services.enhance import PhotoEnhancer
from fotoviewer.services.identity import INDIVIDUALS_COLLECTION
from fotoviewer.services.indexing.detection_indexer import DETECTIONS_COLLECTION
from fotoviewer.services.indexing.face_indexer import FACES_COLLECTION
from fotoviewer.services.indexing.index import Index
from fotoviewer.services.people import PeopleService, PeopleStore
from fotoviewer.services.restoration import LoadedModel, Restorer
from fotoviewer.services.tags import TagService
from fotoviewer.services.working_images import WorkingImages


@pytest.fixture
def fake_services():
    """Mocks handed to the app via the fake lifespan below; tests configure
    their return values directly, no real models/network/personal data involved.
    image_index/individuals_index/detections_index are the real Index class (pure
    numpy, no external deps) so they always match its actual public API.
    """
    image_index = Index()
    image_index.create("image")

    individuals_index = Index()
    individuals_index.create(INDIVIDUALS_COLLECTION)

    detections_index = Index()
    detections_index.create(DETECTIONS_COLLECTION)

    faces_index = Index()
    faces_index.create(FACES_COLLECTION)

    return {
        "image_processor": MagicMock(),
        "object_detector": MagicMock(),
        "image_index": image_index,
        "individuals_index": individuals_index,
        "detections_index": detections_index,
        "faces_index": faces_index,
        "face_analyzer": FakeFaceAnalyzer(),
    }


class FakeTagProcessor:
    """Stands in for SigLIP2 in tag tests: the text features of the n-th tag description
    are the n-th unit vector, so column n of an image's features is its probability for
    tag n (images with features [0.9, 0.0] are "beach", [0.0, 0.9] "dog")."""

    def __init__(self):
        self._texts = []

    def compute_text_features(self, text):
        import numpy as np

        if text not in self._texts:
            self._texts.append(text)
        features = np.zeros((1, 2))
        features[0, self._texts.index(text)] = 1.0
        return features

    def match_probabilities(self, image_features, text_features):
        import numpy as np

        return np.clip(np.asarray(image_features, dtype=float)[:, :2] @ np.asarray(text_features).T, 0, 1)


TEST_TAGS = {"beach": "a beach", "dog": "a dog"}


class FakeFaceAnalyzer:
    """Stands in for YuNet + SFace: finds one face in every image of at least 100×100 px,
    at a fixed box, whose embedding depends only on the image's average color — so photos
    of the same color show "the same person"."""

    def analyze(self, image):
        import numpy as np

        from fotoviewer.services.face_recognition import DetectedFace

        image = image.convert("RGB")
        if image.width < 100 or image.height < 100:
            return []
        color = np.array(image.resize((1, 1)).getpixel((0, 0)), dtype=np.float32)
        rng = np.random.default_rng(int(color[0]) * 65536 + int(color[1]) * 256 + int(color[2]))
        embedding = rng.normal(size=128).astype(np.float32)
        # Mostly green photos show "a dog's face": detected, but not human.
        human = 0.0 if color[1] > 2 * max(color[0], color[2], 1) else 1.0
        return [DetectedFace(box=(20, 30, 50, 60), embedding=embedding / np.linalg.norm(embedding), human=human)]


def fake_model_loader(weights_path, device):
    """Stands in for spandrel: an "AI model" that inverts the image (scale 1) or repeats
    pixels (upscaling tools, scale taken from the weights file name)."""
    import torch.nn.functional as F

    scale = 4 if "x4" in weights_path.name else 2 if "x2" in weights_path.name else 1
    if scale == 1:
        # *rest: inpainting models also receive the mask.
        return LoadedModel(fn=lambda x, *rest: 1 - x)
    return LoadedModel(fn=lambda x: F.interpolate(x, scale_factor=scale, mode="nearest"), scale=scale)


def fake_downloader(tool, target, on_progress=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"fake weights")


def fake_face_detector_factory(weights_path):
    """Finds one face (in FFHQ layout, half size) in every image of at least 300×250 px."""
    from fotoviewer.services.faces import FFHQ_TEMPLATE

    def detect(rgb):
        return [FFHQ_TEMPLATE * 0.5 + 20] if rgb.shape[0] >= 250 and rgb.shape[1] >= 300 else []

    return detect


@pytest.fixture
def restorer(tmp_path):
    return Restorer(
        "cpu",
        str(tmp_path / "models"),
        loader=fake_model_loader,
        downloader=fake_downloader,
        face_detector_factory=fake_face_detector_factory,
    )


@pytest.fixture
def include_hidden():
    """FOTOVIEWER_INCLUDE_HIDDEN of the test app; override with parametrize."""
    return False


@pytest.fixture
def language():
    """UI language of the test app; pinned so a local .env cannot change test results.
    Override per test with @pytest.mark.parametrize("language", ["de"])."""
    return "en"


@pytest.fixture
def client(tmp_path, fake_services, language, restorer, include_hidden):
    @asynccontextmanager
    async def fake_lifespan(app):
        app.state.image_processor = fake_services["image_processor"]
        app.state.object_detector = fake_services["object_detector"]
        app.state.image_index = fake_services["image_index"]
        app.state.individuals_index = fake_services["individuals_index"]
        app.state.detections_index = fake_services["detections_index"]
        app.state.date_cache = DateCache()
        app.state.faces_index = fake_services["faces_index"]
        app.state.face_analyzer = fake_services["face_analyzer"]
        app.state.people_store = PeopleStore()
        app.state.people_service = PeopleService(app.state.faces_index, app.state.people_store, 0.4)
        app.state.tag_service = TagService(FakeTagProcessor(), app.state.image_index, 0.5, TEST_TAGS)
        app.state.photo_enhancer = PhotoEnhancer("cpu", WorkingImages(str(tmp_path / ".edits")))
        app.state.restorer = restorer
        app.state.import_status = {"running": False, "phase": "idle", "error": None, "copy_result": None}
        app.state.reindex_status = {"running": False, "phase": "idle", "error": None}
        yield

    settings = Settings(
        images_path=str(tmp_path), index_dir=str(tmp_path), language=language, include_hidden=include_hidden
    )
    app = create_app(settings=settings, lifespan=fake_lifespan)

    with TestClient(app) as test_client:
        yield test_client
