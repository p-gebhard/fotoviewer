import numpy as np
from PIL import Image

from fotoviewer.services.face_recognition import DetectedFace, decode_faces
from fotoviewer.services.indexing.face_indexer import FACES_COLLECTION, FaceIndexer
from fotoviewer.services.indexing.index import Index


class CountingAnalyzer:
    def __init__(self):
        self.calls = 0

    def analyze(self, image):
        self.calls += 1
        embedding = np.ones(128, dtype=np.float32) / np.sqrt(128)
        return [DetectedFace((1, 2, 3, 4), embedding), DetectedFace((5, 6, 7, 8), embedding)]


def test_indexes_every_face_incrementally(tmp_path):
    library, out = tmp_path / "lib", tmp_path / "idx"
    library.mkdir()
    Image.new("RGB", (20, 20)).save(library / "a.jpg")
    analyzer = CountingAnalyzer()

    result = FaceIndexer(analyzer).index_folder(str(library), str(out))
    assert result["entries"] == 2 and analyzer.calls == 1

    index = Index()
    index.load(FACES_COLLECTION, str(out / "faces.npz"))
    assert [str(f) for f in index.files(FACES_COLLECTION)] == ["a.jpg", "a.jpg"]
    _, boxes = decode_faces(index.features(FACES_COLLECTION))
    assert boxes.tolist() == [[1, 2, 3, 4], [5, 6, 7, 8]]

    Image.new("RGB", (20, 20)).save(library / "b.jpg")
    result = FaceIndexer(analyzer).index_folder(str(library), str(out))
    assert result["entries"] == 4 and result["reused"] == 1 and analyzer.calls == 2
