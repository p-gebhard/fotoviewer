import os
from typing import Any

import numpy as np

from fotoviewer.services.similarity import cosine_scores


class Index:
    """Named collections of (file, feature) entries, each with an optional object class
    (e.g. "dog" for a detected object; "" if unknown). Saved as .npz; files written before
    classes existed load with all classes unknown."""

    def __init__(self):
        self._loaded_indices = {}

    def exists(self, name: str) -> bool:
        return name in self._loaded_indices

    def create(self, name: str) -> None:
        new_collection = {
            "files": np.array([]),
            "features": np.array([]),
            "classes": np.array([], dtype=str),
        }
        self._loaded_indices[name] = new_collection

    def drop(self, name: str) -> None:
        del self._loaded_indices[name]

    def load(self, name: str, filename: str) -> None:
        container = np.load(file=filename)
        files = container["files"]
        classes = container["classes"] if "classes" in container.files else np.full(len(files), "", dtype=str)
        self._loaded_indices[name] = {
            "files": files,
            "features": container["features"],
            "classes": classes,
        }

    def load_or_create(self, name: str, filename: str) -> None:
        if os.path.exists(filename):
            self.load(name, filename)
        else:
            self.create(name)

    def save(self, name: str, filename: str) -> None:
        index = self._loaded_indices[name]
        with open(filename, "wb") as f:
            np.savez(
                f,
                features=np.array(index["features"], dtype=np.float32),
                files=np.array(index["files"], dtype=str),
                classes=np.array(index["classes"], dtype=str),
            )

    def num_features(self, name: str) -> int:
        return len(self._loaded_indices[name]["features"])

    def files(self, name: str) -> np.ndarray:
        return self._loaded_indices[name]["files"]

    def features(self, name: str) -> np.ndarray:
        return self._loaded_indices[name]["features"]

    def classes(self, name: str) -> np.ndarray:
        """Object class per entry ("" = unknown), aligned with files() and features()."""
        return self._loaded_indices[name]["classes"]

    def set_classes(self, name: str, classes: list[str]) -> None:
        index = self._loaded_indices[name]
        if len(classes) != len(index["files"]):
            raise ValueError("one class per entry required")
        index["classes"] = np.array(classes, dtype=str)

    def add(self, name: str, file: str, features: np.ndarray, object_class: str = "") -> None:
        index = self._loaded_indices[name]
        index["files"] = np.hstack([index["files"], file])
        index["classes"] = np.hstack([index["classes"], np.array([object_class], dtype=str)])
        if index["features"].size:
            index["features"] = np.vstack([index["features"], features])
        else:
            index["features"] = features

    def add_batch(self, name: str, files: list[str], features: np.ndarray, classes: list[str] | None = None) -> None:
        index = self._loaded_indices[name]
        new_files = np.array(files, dtype=str)
        new_classes = np.array(classes if classes is not None else [""] * len(files), dtype=str)
        if len(new_classes) != len(new_files):
            raise ValueError("one class per entry required")
        if index["features"].size:
            index["features"] = np.vstack([index["features"], features])
            index["files"] = np.hstack([index["files"], new_files])
            index["classes"] = np.hstack([index["classes"], new_classes])
        else:
            index["features"] = features
            index["files"] = new_files
            index["classes"] = new_classes

    def remove_entries(self, name: str, values_to_remove: set) -> None:
        files = list(self._loaded_indices[name]["files"])
        keep = [i for i, f in enumerate(files) if str(f) not in values_to_remove]
        if not keep:
            self.create(name)
            return
        kept_files = [files[i] for i in keep]
        kept_features = self._loaded_indices[name]["features"][keep]
        kept_classes = [str(c) for c in self._loaded_indices[name]["classes"][keep]]
        self.drop(name)
        self.create(name)
        self.add_batch(name, kept_files, kept_features, kept_classes)

    def search(self, name: str, embedding: np.ndarray, k: int) -> list[dict[str, Any]]:
        if self.num_features(name) == 0:
            return []
        catalog_features = self._loaded_indices[name]["features"]
        files = self._loaded_indices[name]["files"]
        scores = cosine_scores(catalog_features, embedding)[:, 0]
        sorted_label_indices = np.argsort(scores)[::-1][:k]
        scores = scores.astype(dtype=float)
        return [{"file": files[idx], "score": scores[idx]} for idx in sorted_label_indices]
