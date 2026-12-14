import numpy as np
from PIL import Image

from fotoviewer.services.image_processor import ImageProcessor
from fotoviewer.services.indexing.index import Index
from fotoviewer.services.similarity import cosine_scores

INDIVIDUALS_COLLECTION = "individuals"


def crop_detection(image: Image.Image, bbox: list[float]) -> Image.Image:
    return image.crop(tuple(bbox))


def _has_entries(individuals_index: Index) -> bool:
    return (
        individuals_index.exists(INDIVIDUALS_COLLECTION) and individuals_index.num_features(INDIVIDUALS_COLLECTION) > 0
    )


def comparable_entries(entry_classes: np.ndarray, object_class: str) -> np.ndarray:
    """Which reference entries an object of object_class may be compared with: only those
    of the same class (a car is never compared with the references of a dog). An unknown
    class on either side ("") does not restrict, as before classes were recorded."""
    if not object_class:
        return np.ones(len(entry_classes), dtype=bool)
    return (entry_classes == object_class) | (entry_classes == "")


def _best_name(scores: np.ndarray, names: np.ndarray, allowed: np.ndarray, threshold: float):
    # Averaging across all reference photos of a name (instead of trusting a single
    # closest embedding) smooths out one-off false positives from an unlucky crop.
    best_name, best_score = None, 0.0
    for name in np.unique(names[allowed]):
        average = float(scores[allowed & (names == name)].mean())
        if average > best_score:
            best_name, best_score = str(name), average
    if best_name is not None and best_score >= threshold:
        return best_name, best_score
    return None, None


def identify_embeddings(
    individuals_index: Index, embeddings: np.ndarray, object_classes, threshold: float
) -> list[tuple[str | None, float | None]]:
    """(name, score) or (None, None) per row of embeddings, each compared only with the
    references of its object class (see comparable_entries)."""
    if not _has_entries(individuals_index) or len(embeddings) == 0:
        return [(None, None)] * len(embeddings)
    names = np.asarray(individuals_index.files(INDIVIDUALS_COLLECTION)).astype(str)
    entry_classes = np.asarray(individuals_index.classes(INDIVIDUALS_COLLECTION)).astype(str)
    scores = cosine_scores(individuals_index.features(INDIVIDUALS_COLLECTION), embeddings)  # (entries, queries)
    allowed_by_class: dict[str, np.ndarray] = {}
    results = []
    for column, object_class in enumerate(object_classes):
        object_class = str(object_class)
        if object_class not in allowed_by_class:
            allowed_by_class[object_class] = comparable_entries(entry_classes, object_class)
        results.append(_best_name(scores[:, column], names, allowed_by_class[object_class], threshold))
    return results


def identify_embedding(
    individuals_index: Index, embedding: np.ndarray, threshold: float, object_class: str = ""
) -> tuple[str | None, float | None]:
    return identify_embeddings(individuals_index, embedding.reshape(1, -1), [object_class], threshold)[0]


def identify_crop(
    image_processor: ImageProcessor,
    individuals_index: Index,
    crop_image: Image.Image,
    threshold: float,
    object_class: str = "",
) -> tuple[str | None, float | None]:
    if not _has_entries(individuals_index):
        return None, None

    features = image_processor.compute_image_features(crop_image)
    return identify_embedding(individuals_index, features, threshold, object_class)


def identify_detections(
    image_processor: ImageProcessor,
    individuals_index: Index,
    image: Image.Image,
    detections: list[dict],
    threshold: float,
) -> list[dict]:
    """Detected objects with the individual each one is (if any): first the detector says
    what the object is, then only individuals of that kind are considered."""
    enriched = []
    for detection in detections:
        crop_image = crop_detection(image, detection["bbox"])
        identity, identity_score = identify_crop(
            image_processor, individuals_index, crop_image, threshold, detection.get("label", "")
        )
        enriched.append({**detection, "identity": identity, "identity_score": identity_score})
    return enriched


def register_individual(
    image_processor: ImageProcessor,
    individuals_index: Index,
    image: Image.Image,
    bbox: list[float],
    name: str,
    object_class: str = "",
) -> None:
    """Adds a reference of name: the crop's embedding and the object class the detector
    gave it (e.g. "dog"), so that later only objects of that class are compared with it."""
    crop_image = crop_detection(image, bbox)
    features = image_processor.compute_image_features(crop_image)
    if not individuals_index.exists(INDIVIDUALS_COLLECTION):
        individuals_index.create(INDIVIDUALS_COLLECTION)
    individuals_index.add(INDIVIDUALS_COLLECTION, name, features, object_class)
