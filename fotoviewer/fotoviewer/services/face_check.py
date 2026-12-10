"""Is a detected "face" really a human face?

The face detector (YuNet) also fires on dog and cat faces; their recognition embeddings
then happen to resemble some person, and the animal gets that person's name. SigLIP2
(already loaded for search) is asked what the face crop shows: a human face or an animal
(or a statue). Measured on a real library: dog and cat faces score 0.00, human faces —
even when a pet is cuddled into the crop — 0.09 and above, so a low threshold separates
them cleanly.
"""

from collections.abc import Sequence

import numpy as np
from PIL import Image

from fotoviewer.services.image_processor import ImageProcessor

HUMAN = "a human face"
NOT_HUMAN = ["the face of a dog", "the face of a cat", "an animal", "a statue"]
# Crop around the face box: a little context helps, too much lets a cuddled pet dominate.
CROP_FACTOR = 1.2


def face_crop(image: Image.Image, box: tuple[float, float, float, float], factor: float = CROP_FACTOR) -> Image.Image:
    """Square crop around a face box (x, y, w, h in the image's coordinates)."""
    x, y, w, h = box
    half = max(w, h) * factor / 2
    cx, cy = x + w / 2, y + h / 2
    return image.crop(
        (
            max(0, round(cx - half)),
            max(0, round(cy - half)),
            min(image.width, round(cx + half)),
            min(image.height, round(cy + half)),
        )
    )


class FaceChecker:
    """Scores face crops: share of "human face" against the most likely non-human
    description, 0 (clearly an animal) .. 1 (clearly human)."""

    def __init__(self, image_processor: ImageProcessor) -> None:
        self._image_processor = image_processor
        self._text_features: np.ndarray | None = None

    def _texts(self) -> np.ndarray:
        if self._text_features is None:
            self._text_features = np.vstack(
                [self._image_processor.compute_text_features(f"a photo of {text}") for text in [HUMAN, *NOT_HUMAN]]
            )
        return self._text_features

    def human_scores(self, crops: Sequence[Image.Image]) -> list[float]:
        scores = []
        for crop in crops:
            probabilities = self._image_processor.match_probabilities(
                self._image_processor.compute_image_features(crop), self._texts()
            )[0]
            human, other = float(probabilities[0]), float(probabilities[1:].max())
            scores.append(human / (human + other) if human + other > 0 else 1.0)
        return scores
