"""Automatic tags ("beach", "dog", "snow", ...) derived from the search index.

Every photo's SigLIP2 embedding is already in the search index; comparing it with the
text embedding of a short description per tag ("a photo of a beach") yields the
probability that the tag applies. This needs no extra model and no indexing run: the
text embeddings are computed once, the comparison for the whole library is a single
matrix multiplication. Tags are recomputed automatically when the index changes.
"""

import threading
from dataclasses import dataclass, field

import numpy as np

from fotoviewer.services.image_processor import ImageProcessor
from fotoviewer.services.indexing.index import Index
from fotoviewer.services.indexing.indexer import IMAGE_COLLECTION

# Tag key -> English description for SigLIP2 (prompted as "a photo of <description>").
# The UI shows localized labels ("tags.<key>" in the locales).
TAG_DESCRIPTIONS: dict[str, str] = {
    "beach": "a beach",
    "sea": "the sea",
    "lake": "a lake",
    "river": "a river",
    "waterfall": "a waterfall",
    "mountains": "mountains",
    "hiking": "a mountain hike",
    "snow": "snow",
    "forest": "a forest",
    "desert": "a desert",
    "city": "a city",
    "church": "a church",
    "museum": "a museum",
    "sunset": "a sunset",
    "night": "a night scene",
    "fireworks": "fireworks",
    "concert": "a concert",
    "wedding": "a wedding",
    "birthday": "a birthday cake",
    "christmas": "a christmas tree",
    "group": "a group of people",
    "selfie": "a selfie",
    "baby": "a baby",
    "dog": "a dog",
    "cat": "a cat",
    "horse": "a horse",
    "bird": "a bird",
    "food": "food",
    "flowers": "flowers",
    "garden": "a garden",
    "playground": "a playground",
    "swimming_pool": "a swimming pool",
    "car": "a car",
    "bicycle": "a bicycle",
    "boat": "a boat",
    "train": "a train",
    "airplane": "an airplane",
    "document": "a document",
    "screenshot": "a screenshot",
}


def prompt(description: str) -> str:
    return f"a photo of {description}"


@dataclass
class TagTable:
    files: list[str] = field(default_factory=list)
    keys: list[str] = field(default_factory=list)
    probabilities: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    threshold: float = 0.0

    def assigned(self) -> np.ndarray:
        return self.probabilities >= self.threshold


class TagService:
    """Tags of all indexed photos; cached until the search index is reloaded."""

    def __init__(
        self,
        image_processor: ImageProcessor,
        image_index: Index,
        threshold: float,
        descriptions: dict[str, str] = TAG_DESCRIPTIONS,
    ) -> None:
        self._image_processor = image_processor
        self._image_index = image_index
        self.threshold = threshold
        self._descriptions = descriptions
        self._text_features: np.ndarray | None = None
        self._cache_key = None
        self._cache: TagTable | None = None
        self._lock = threading.Lock()

    def _tag_text_features(self) -> np.ndarray:
        if self._text_features is None:
            self._text_features = np.vstack(
                [self._image_processor.compute_text_features(prompt(d)) for d in self._descriptions.values()]
            )
        return self._text_features

    def table(self) -> TagTable:
        if not self._image_index.exists(IMAGE_COLLECTION) or self._image_index.num_features(IMAGE_COLLECTION) == 0:
            return TagTable(keys=list(self._descriptions), threshold=self.threshold)
        files, features = self._image_index.files(IMAGE_COLLECTION), self._image_index.features(IMAGE_COLLECTION)
        key = (id(features), len(files), self.threshold)
        with self._lock:
            if self._cache_key != key:
                probabilities = self._image_processor.match_probabilities(features, self._tag_text_features())
                self._cache = TagTable(
                    [str(f) for f in files], list(self._descriptions), probabilities.astype(np.float32), self.threshold
                )
                self._cache_key = key
            return self._cache

    def tag_counts(self) -> list[dict]:
        """Tags that apply to at least one photo, most frequent first."""
        table = self.table()
        counts = table.assigned().sum(axis=0) if len(table.files) else np.zeros(len(table.keys), dtype=int)
        result = [{"key": k, "count": int(c)} for k, c in zip(table.keys, counts, strict=True) if c > 0]
        return sorted(result, key=lambda t: (-t["count"], t["key"]))

    def tags_of(self, path: str) -> list[str]:
        """Tags of one photo, most certain first."""
        table = self.table()
        try:
            row = table.files.index(path)
        except ValueError:
            return []
        probabilities = table.probabilities[row]
        order = np.argsort(-probabilities)
        return [table.keys[k] for k in order if probabilities[k] >= table.threshold]

    def photos_with(self, tag: str) -> list[str]:
        """Photos with the tag, most certain first; [] for unknown tags."""
        table = self.table()
        if tag not in table.keys or not len(table.files):
            return []
        column = table.probabilities[:, table.keys.index(tag)]
        order = np.argsort(-column)
        return [table.files[i] for i in order if column[i] >= table.threshold]
