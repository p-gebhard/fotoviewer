from fotoviewer.services.face_recognition import FACE_MODEL_KEY, FaceAnalyzer, encode_face
from fotoviewer.services.indexing.batch import ProgressCallback, run_batch_indexing

FACES_COLLECTION = "faces"
FACES_INDEX_FILENAME = "faces.npz"


class FaceIndexer:
    """Indexes every face of the library: one entry per face, labeled with the photo
    path, holding its recognition embedding and box (see face_recognition.encode_face)."""

    def __init__(self, face_analyzer: FaceAnalyzer) -> None:
        self._face_analyzer = face_analyzer

    def index_folder(
        self,
        images_path: str,
        output_path: str,
        full: bool = False,
        on_progress: ProgressCallback | None = None,
        include_hidden: bool = False,
    ) -> dict:
        def extract(image, rel_path):
            return [(rel_path, encode_face(face)) for face in self._face_analyzer.analyze(image)]

        result = run_batch_indexing(
            images_path,
            output_path,
            FACES_COLLECTION,
            FACES_INDEX_FILENAME,
            "Indexing faces",
            extract,
            model_key=FACE_MODEL_KEY,
            full=full,
            on_progress=on_progress,
            include_hidden=include_hidden,
        )
        print(
            f"Face index: {result['entries']} faces across {result['images']} images "
            f"({result['processed']} processed, {result['reused']} unchanged, {result['removed']} removed)"
        )
        return result
