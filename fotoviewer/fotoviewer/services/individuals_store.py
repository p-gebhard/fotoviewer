import json
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from fotoviewer.services.identity import INDIVIDUALS_COLLECTION
from fotoviewer.services.image_files import ImageNotFoundError, resolve_image_path
from fotoviewer.services.indexing.index import Index
from fotoviewer.services.orientation import orientation, upright_box, upright_rgb


class IndividualEntryNotFoundError(Exception):
    pass


def _meta_path(index_dir: str) -> Path:
    return Path(index_dir) / "individuals_meta.json"


def _index_path(index_dir: str) -> Path:
    return Path(index_dir) / "individuals.npz"


def _load_metadata(index_dir: str, count: int) -> list[dict]:
    path = _meta_path(index_dir)
    meta = json.loads(path.read_text()) if path.exists() else []
    missing = count - len(meta)
    if missing > 0:
        meta += [{"id": str(uuid.uuid4()), "path": None, "bbox": None} for _ in range(missing)]
    return meta[:count]


def _save_metadata(index_dir: str, meta: list[dict]) -> None:
    _meta_path(index_dir).write_text(json.dumps(meta))


def _save_index(index_dir: str, individuals_index: Index) -> None:
    individuals_index.save(INDIVIDUALS_COLLECTION, str(_index_path(index_dir)))


def _classes(individuals_index: Index) -> list[str]:
    return [str(c) for c in individuals_index.classes(INDIVIDUALS_COLLECTION)]


def _rewrite(
    index_dir: str,
    individuals_index: Index,
    names: list[str],
    features: np.ndarray,
    meta: list[dict],
    classes: list[str],
) -> None:
    individuals_index.drop(INDIVIDUALS_COLLECTION)
    individuals_index.create(INDIVIDUALS_COLLECTION)
    if names:
        individuals_index.add_batch(INDIVIDUALS_COLLECTION, names, features, classes)
    _save_index(index_dir, individuals_index)
    _save_metadata(index_dir, meta)


def append_entry(index_dir: str, individuals_index: Index, path: str, bbox: list[float]) -> dict:
    count = individuals_index.num_features(INDIVIDUALS_COLLECTION)
    meta = _load_metadata(index_dir, count - 1)
    entry = {"id": str(uuid.uuid4()), "path": path, "bbox": bbox, "upright": True}
    meta.append(entry)
    _save_metadata(index_dir, meta)
    return entry


def list_individuals(index_dir: str, individuals_index: Index) -> list[dict]:
    if not individuals_index.exists(INDIVIDUALS_COLLECTION):
        return []
    names = individuals_index.files(INDIVIDUALS_COLLECTION)
    meta = _load_metadata(index_dir, len(names))

    grouped: dict[str, list[dict]] = {}
    for name, entry, object_class in zip(names, meta, _classes(individuals_index), strict=True):
        grouped.setdefault(str(name), []).append({**entry, "object_class": object_class})

    return [{"name": name, "entries": entries} for name, entries in grouped.items()]


def get_entry(index_dir: str, individuals_index: Index, entry_id: str) -> dict:
    names = individuals_index.files(INDIVIDUALS_COLLECTION) if individuals_index.exists(INDIVIDUALS_COLLECTION) else []
    meta = _load_metadata(index_dir, len(names))
    for entry in meta:
        if entry["id"] == entry_id:
            return entry
    raise IndividualEntryNotFoundError(entry_id)


def _position_of(meta: list[dict], entry_id: str) -> int:
    for i, entry in enumerate(meta):
        if entry["id"] == entry_id:
            return i
    raise IndividualEntryNotFoundError(entry_id)


def rename_entry(index_dir: str, individuals_index: Index, entry_id: str, new_name: str) -> None:
    names = list(individuals_index.files(INDIVIDUALS_COLLECTION))
    meta = _load_metadata(index_dir, len(names))
    position = _position_of(meta, entry_id)
    names[position] = new_name
    features = individuals_index.features(INDIVIDUALS_COLLECTION)
    _rewrite(index_dir, individuals_index, names, features, meta, _classes(individuals_index))


def delete_entry(index_dir: str, individuals_index: Index, entry_id: str) -> None:
    names = list(individuals_index.files(INDIVIDUALS_COLLECTION))
    meta = _load_metadata(index_dir, len(names))
    position = _position_of(meta, entry_id)

    classes = _classes(individuals_index)
    del names[position]
    del meta[position]
    del classes[position]
    features = individuals_index.features(INDIVIDUALS_COLLECTION)
    remaining_features = np.delete(features, position, axis=0)
    _rewrite(index_dir, individuals_index, names, remaining_features, meta, classes)


def rename_group(index_dir: str, individuals_index: Index, old_name: str, new_name: str) -> None:
    names = list(individuals_index.files(INDIVIDUALS_COLLECTION))
    meta = _load_metadata(index_dir, len(names))
    updated_names = [new_name if n == old_name else n for n in names]
    features = individuals_index.features(INDIVIDUALS_COLLECTION)
    _rewrite(index_dir, individuals_index, updated_names, features, meta, _classes(individuals_index))


def delete_group(index_dir: str, individuals_index: Index, name: str) -> None:
    names = list(individuals_index.files(INDIVIDUALS_COLLECTION))
    meta = _load_metadata(index_dir, len(names))
    keep = [i for i, n in enumerate(names) if n != name]

    classes = _classes(individuals_index)
    kept_names = [names[i] for i in keep]
    kept_meta = [meta[i] for i in keep]
    kept_classes = [classes[i] for i in keep]
    features = individuals_index.features(INDIVIDUALS_COLLECTION)
    kept_features = features[keep] if keep else np.array([])
    _rewrite(index_dir, individuals_index, kept_names, kept_features, kept_meta, kept_classes)


def make_entries_upright(
    index_dir: str, individuals_index: Index, embed, images_path: str, include_hidden: bool = False
) -> int:
    """Converts reference entries saved before photos were analysed upright: their box is
    on the stored pixels, which for photos with an EXIF rotation are turned against the
    shown photo. Such boxes are moved onto the upright photo and the entry's embedding is
    recomputed from the upright crop with embed(crop) -> features. Every entry that could
    be checked is marked "upright"; entries whose photo is missing are retried next time.
    Returns the number of entries converted; saves index and metadata if anything changed."""
    if not individuals_index.exists(INDIVIDUALS_COLLECTION):
        return 0
    names = individuals_index.files(INDIVIDUALS_COLLECTION)
    meta = _load_metadata(index_dir, len(names))
    features = individuals_index.features(INDIVIDUALS_COLLECTION).copy()
    checked = converted = 0
    for position, entry in enumerate(meta):
        if entry.get("upright") or not entry["path"] or not entry["bbox"]:
            continue
        try:
            full_path = resolve_image_path(images_path, entry["path"], include_hidden)
            with Image.open(full_path) as image:
                value = orientation(image)
                if value != 1:
                    bbox = upright_box(entry["bbox"], image.size, value)
                    features[position] = np.asarray(embed(upright_rgb(image).crop(tuple(bbox)))).reshape(-1)
                    entry["bbox"] = bbox
                    converted += 1
        except ImageNotFoundError, OSError:
            continue
        entry["upright"] = True
        checked += 1
    if converted:
        _rewrite(index_dir, individuals_index, [str(n) for n in names], features, meta, _classes(individuals_index))
    elif checked:
        _save_metadata(index_dir, meta)
    return converted


MIN_CLASS_OVERLAP = 0.5  # IoU between a saved box and a detection to take over its class


def _iou(a: list[float], b: list[float]) -> float:
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def classify_unknown_entries(
    index_dir: str, individuals_index: Index, detect, images_path: str, include_hidden: bool = False
) -> int:
    """Fills in the object class of reference entries saved before classes were recorded:
    runs detect(image) -> [{"label", "bbox"}] on the entry's photo and takes the class of
    the detection that overlaps the saved box best (the box came from a detection, so it
    is normally the same). Entries whose photo is gone or that no detection overlaps stay
    unknown. Returns the number of entries classified; saves the index if any."""
    if not individuals_index.exists(INDIVIDUALS_COLLECTION):
        return 0
    classes = _classes(individuals_index)
    meta = _load_metadata(index_dir, len(classes))
    classified = 0
    for position, (object_class, entry) in enumerate(zip(classes, meta, strict=True)):
        if object_class or not entry["path"] or not entry["bbox"]:
            continue
        try:
            full_path = resolve_image_path(images_path, entry["path"], include_hidden)
            with Image.open(full_path) as image:
                detections = detect(upright_rgb(image))
        except ImageNotFoundError, OSError:
            continue
        best = max(detections, key=lambda d: _iou(d["bbox"], entry["bbox"]), default=None)
        if best is not None and _iou(best["bbox"], entry["bbox"]) >= MIN_CLASS_OVERLAP:
            classes[position] = best["label"]
            classified += 1
    if classified:
        individuals_index.set_classes(INDIVIDUALS_COLLECTION, classes)
        _save_index(index_dir, individuals_index)
    return classified
