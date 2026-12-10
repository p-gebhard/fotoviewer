import numpy as np
import pytest
from PIL import Image

from fotoviewer.services.face_check import NOT_HUMAN, FaceChecker, face_crop
from fotoviewer.services.face_recognition import DetectedFace, decode_faces, decode_human_scores, encode_face


class FakeProcessor:
    """Text i -> unit vector i; image features = [human, dog, cat, animal, statue] weights
    taken from the crop's average color (red = human, green = dog)."""

    def compute_text_features(self, text):
        texts = ["a photo of a human face", *[f"a photo of {t}" for t in NOT_HUMAN]]
        features = np.zeros((1, len(texts)))
        features[0, texts.index(text)] = 1.0
        return features

    def compute_image_features(self, image):
        r, g, _ = image.convert("RGB").resize((1, 1)).getpixel((0, 0))
        return np.array([[r / 255, g / 255, 0.0, 0.0, 0.0]])

    def match_probabilities(self, image_features, text_features):
        return np.asarray(image_features) @ np.asarray(text_features).T


def test_human_scores():
    checker = FaceChecker(FakeProcessor())
    scores = checker.human_scores([Image.new("RGB", (10, 10), (200, 0, 0)), Image.new("RGB", (10, 10), (0, 200, 0))])
    assert scores == [pytest.approx(1.0), pytest.approx(0.0)]


def test_face_crop_is_square_around_box_and_clipped():
    image = Image.new("RGB", (100, 80))
    assert face_crop(image, (40, 30, 20, 20), factor=1.0).size == (20, 20)
    assert face_crop(image, (0, 0, 20, 20), factor=2.0).size == (30, 30)  # clipped at the edge


def test_human_score_is_stored_and_old_rows_count_as_human():
    embedding = np.ones(128, dtype=np.float32) / np.sqrt(128)
    rows = np.vstack(
        [encode_face(DetectedFace((1, 2, 3, 4), embedding, 0.02)), encode_face(DetectedFace((5, 6, 7, 8), embedding))]
    )
    assert decode_human_scores(rows).tolist() == pytest.approx([0.02, 1.0])
    assert decode_faces(rows)[1].tolist() == [[1, 2, 3, 4], [5, 6, 7, 8]]

    old_rows = rows[:, :132]  # index built before the human score existed
    assert decode_human_scores(old_rows).tolist() == [1.0, 1.0]
    assert decode_faces(old_rows)[1].tolist() == [[1, 2, 3, 4], [5, 6, 7, 8]]
