"""People: names given to faces, recognition of the remaining faces and suggestions
("who is this?") for faces nobody has named yet.

- PeopleStore persists what the user decided: which face shows whom, which automatic
  match was wrong ("not this person") and which faces to ignore (strangers).
- PeopleService combines that with the face index: every unnamed face is compared to
  all named faces and gets the most similar person's name if the similarity reaches the
  threshold; faces that stay unknown are grouped into clusters of the same person.
"""

import json
import os
import threading
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from fotoviewer.services.capture_dates import PartialDate
from fotoviewer.services.face_recognition import FaceAnalyzer, decode_faces, decode_human_scores, encode_face, face_id
from fotoviewer.services.image_files import resolve_image_path
from fotoviewer.services.indexing.face_indexer import FACES_COLLECTION
from fotoviewer.services.indexing.index import Index

PEOPLE_FILENAME = "people.json"
# Similarity a face needs to its cluster's average to join it. Stricter than the
# recognition threshold, so suggested clusters rarely mix two people.
CLUSTER_THRESHOLD = 0.42
# Clusters smaller than this are not suggested.
MIN_CLUSTER_SIZE = 2


class PersonNotFoundError(Exception):
    pass


class PeopleStore:
    """Thread-safe, persistent store of the user's decisions about faces (by face id)."""

    def __init__(self, path: str | None = None) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._names: dict[str, str] = {}
        self._rejected: dict[str, list[str]] = {}
        self._ignored: set[str] = set()
        # Per person (by name): {"birth_date": "YYYY[-MM[-DD]]"}.
        self._persons: dict[str, dict] = {}
        self.version = 0
        if path:
            try:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
                self._names = dict(data.get("names", {}))
                self._rejected = {k: list(v) for k, v in data.get("rejected", {}).items()}
                self._ignored = set(data.get("ignored", []))
                self._persons = {k: dict(v) for k, v in data.get("persons", {}).items()}
            except OSError, ValueError, AttributeError:
                pass

    def snapshot(self) -> tuple[dict[str, str], dict[str, list[str]], set[str], int]:
        with self._lock:
            return dict(self._names), {k: list(v) for k, v in self._rejected.items()}, set(self._ignored), self.version

    def person_names(self) -> list[str]:
        with self._lock:
            return sorted(set(self._names.values()), key=str.casefold)

    def _changed(self) -> None:
        self.version += 1
        if not self._path:
            return
        os.makedirs(os.path.dirname(self._path) or ".", exist_ok=True)
        tmp_path = self._path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "names": self._names,
                    "rejected": self._rejected,
                    "ignored": sorted(self._ignored),
                    "persons": self._persons,
                },
                f,
                ensure_ascii=False,
            )
        os.replace(tmp_path, self._path)

    def birth_date(self, name: str) -> PartialDate | None:
        with self._lock:
            value = self._persons.get(name, {}).get("birth_date")
        try:
            return PartialDate.parse(value) if value else None
        except ValueError:
            return None

    def birth_dates(self) -> dict[str, PartialDate]:
        with self._lock:
            names = list(self._persons)
        return {name: date for name in names if (date := self.birth_date(name))}

    def set_birth_date(self, name: str, birth_date: PartialDate | None) -> None:
        """Sets (or with None removes) the birth date of a named person."""
        with self._lock:
            if name not in set(self._names.values()):
                raise PersonNotFoundError(name)
            details = self._persons.setdefault(name, {})
            if birth_date is None:
                details.pop("birth_date", None)
            else:
                details["birth_date"] = birth_date.iso()
            if not details:
                del self._persons[name]
            self._changed()

    def assign(self, face_ids: list[str], name: str) -> None:
        """Names faces (also un-ignores them and lifts a "not this person" for that name)."""
        with self._lock:
            for fid in face_ids:
                self._names[fid] = name
                self._ignored.discard(fid)
                if name in self._rejected.get(fid, []):
                    self._rejected[fid].remove(name)
                    if not self._rejected[fid]:
                        del self._rejected[fid]
            self._changed()

    def reject(self, face_ids: list[str], name: str) -> None:
        """Marks faces as "not <name>": removes the name if given and prevents the faces
        from being recognized as that person again."""
        with self._lock:
            for fid in face_ids:
                if self._names.get(fid) == name:
                    del self._names[fid]
                rejected = self._rejected.setdefault(fid, [])
                if name not in rejected:
                    rejected.append(name)
            self._changed()

    def ignore(self, face_ids: list[str]) -> None:
        """Hides faces from the suggestions (e.g. strangers in the background)."""
        with self._lock:
            for fid in face_ids:
                self._names.pop(fid, None)
                self._ignored.add(fid)
            self._changed()

    def rename_person(self, old: str, new: str) -> None:
        with self._lock:
            ids = [fid for fid, name in self._names.items() if name == old]
            if not ids:
                raise PersonNotFoundError(old)
            for fid in ids:
                self._names[fid] = new
            for names in self._rejected.values():
                if old in names:
                    names[names.index(old)] = new
            # Renaming onto an existing person merges them; keep that person's details.
            old_details = self._persons.pop(old, None)
            if old_details and new not in self._persons:
                self._persons[new] = old_details
            self._changed()

    def delete_person(self, name: str) -> None:
        """Removes the name from all faces; they become unknown again."""
        with self._lock:
            ids = [fid for fid, n in self._names.items() if n == name]
            if not ids:
                raise PersonNotFoundError(name)
            for fid in ids:
                del self._names[fid]
            for fid in list(self._rejected):
                if name in self._rejected[fid]:
                    self._rejected[fid].remove(name)
                    if not self._rejected[fid]:
                        del self._rejected[fid]
            self._persons.pop(name, None)
            self._changed()


@dataclass
class FaceTable:
    """All indexed faces with their (named or recognized) person."""

    ids: list[str] = field(default_factory=list)
    paths: list[str] = field(default_factory=list)
    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), int))
    names: list[str | None] = field(default_factory=list)
    scores: list[float | None] = field(default_factory=list)  # similarity for recognized faces
    sources: list[str | None] = field(default_factory=list)  # "named", "recognized" or None
    ignored: list[bool] = field(default_factory=list)
    clusters: list[list[int]] = field(default_factory=list)  # suggestions, indices into the lists above

    def face(self, i: int) -> dict:
        return {
            "id": self.ids[i],
            "path": self.paths[i],
            "box": [int(v) for v in self.boxes[i]],
            "name": self.names[i],
            "score": self.scores[i],
            "source": self.sources[i],
        }


def _recognize(
    embeddings: np.ndarray,
    names: list[str | None],
    rejected: list[list[str]],
    candidates: np.ndarray,
    threshold: float,
) -> dict[int, tuple[str, float]]:
    """For each candidate face, the most similar person (by their most similar named face)
    if the similarity reaches threshold and the name was not rejected for that face."""
    named = [i for i, name in enumerate(names) if name is not None]
    if not named or len(candidates) == 0:
        return {}
    person_names = sorted({names[i] for i in named})
    column = {name: k for k, name in enumerate(person_names)}
    similarities = embeddings[candidates] @ embeddings[named].T  # (candidates, named faces)
    best = np.full((len(candidates), len(person_names)), -np.inf, dtype=np.float32)
    for j, i in enumerate(named):
        k = column[names[i]]
        best[:, k] = np.maximum(best[:, k], similarities[:, j])

    result = {}
    for row, face in enumerate(candidates):
        for name in rejected[face]:
            if name in column:
                best[row, column[name]] = -np.inf
        k = int(np.argmax(best[row]))
        if best[row, k] >= threshold:
            result[int(face)] = (person_names[k], float(best[row, k]))
    return result


def cluster_faces(embeddings: np.ndarray, threshold: float = CLUSTER_THRESHOLD) -> list[list[int]]:
    """Greedy clustering: each face joins the cluster whose average embedding is most
    similar (if >= threshold), otherwise starts a new one. Comparing with the average
    instead of single members avoids chaining different people together via look-alikes."""
    if len(embeddings) == 0:
        return []
    centroids = np.zeros_like(embeddings, dtype=np.float32)  # at most one cluster per face
    sums = np.zeros_like(embeddings, dtype=np.float32)
    members: list[list[int]] = []
    for i, embedding in enumerate(embeddings):
        count = len(members)
        if count:
            similarities = centroids[:count] @ embedding
            k = int(np.argmax(similarities))
            if similarities[k] >= threshold:
                members[k].append(i)
                sums[k] += embedding
                centroids[k] = sums[k] / (np.linalg.norm(sums[k]) or 1.0)
                continue
        members.append([i])
        sums[count] = embedding
        centroids[count] = embedding
    return members


class PeopleService:
    """Recognition and suggestions over the face index; results are cached until the
    index (reloaded after indexing) or the store changes."""

    def __init__(self, faces_index: Index, store: PeopleStore, threshold: float, human_threshold: float = 0.05) -> None:
        self.faces_index = faces_index
        self.store = store
        self.threshold = threshold
        self.human_threshold = human_threshold
        self._cache_key = None
        self._cache: FaceTable | None = None
        self._lock = threading.Lock()

    def _index_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.faces_index.exists(FACES_COLLECTION):
            return np.array([]), np.zeros((0,))
        return self.faces_index.files(FACES_COLLECTION), self.faces_index.features(FACES_COLLECTION)

    def is_indexed(self) -> bool:
        return self.faces_index.exists(FACES_COLLECTION) and self.faces_index.num_features(FACES_COLLECTION) > 0

    def table(self) -> FaceTable:
        files, features = self._index_arrays()
        names_by_id, rejected_by_id, ignored_ids, version = self.store.snapshot()
        key = (id(features), len(files), version, self.threshold, self.human_threshold)
        with self._lock:
            if self._cache_key == key and self._cache is not None:
                return self._cache

            table = FaceTable()
            if len(files):
                embeddings, boxes = decode_faces(features)
                human = decode_human_scores(features)
                paths = [str(p) for p in files]
                ids = [face_id(p, tuple(int(v) for v in b)) for p, b in zip(paths, boxes, strict=True)]
                names = [names_by_id.get(fid) for fid in ids]
                # Faces that are not human (dogs, cats, statues) count as ignored unless the
                # user named them explicitly.
                ignored = [
                    fid in ignored_ids or (human[i] < self.human_threshold and names[i] is None)
                    for i, fid in enumerate(ids)
                ]
                rejected = [rejected_by_id.get(fid, []) for fid in ids]
                sources = ["named" if n is not None else None for n in names]
                scores: list[float | None] = [None] * len(ids)

                candidates = np.array([i for i, n in enumerate(names) if n is None and not ignored[i]], dtype=int)
                for i, (name, score) in _recognize(embeddings, names, rejected, candidates, self.threshold).items():
                    names[i], scores[i], sources[i] = name, score, "recognized"

                unknown = [i for i in candidates if names[i] is None]
                clusters = [
                    [unknown[j] for j in members]
                    for members in cluster_faces(embeddings[unknown])
                    if len(members) >= MIN_CLUSTER_SIZE
                ]
                clusters.sort(key=len, reverse=True)
                table = FaceTable(ids, paths, boxes, names, scores, sources, ignored, clusters)

            self._cache_key, self._cache = key, table
            return table

    def people(self, samples: int = 6) -> list[dict]:
        """Named people with photo/face counts and a few sample faces (named ones first)."""
        table = self.table()
        by_name: dict[str, list[int]] = {}
        for i, name in enumerate(table.names):
            if name is not None:
                by_name.setdefault(name, []).append(i)
        result = []
        for name, indices in by_name.items():
            indices.sort(key=lambda i: table.sources[i] != "named")
            result.append(
                {
                    "name": name,
                    "face_count": len(indices),
                    "photo_count": len({table.paths[i] for i in indices}),
                    "sample_faces": [table.ids[i] for i in indices[:samples]],
                }
            )
        return sorted(result, key=lambda p: (-p["photo_count"], p["name"].casefold()))

    def suggestions(self, limit: int = 30, samples: int = 12) -> list[dict]:
        table = self.table()
        return [
            {
                "face_ids": [table.ids[i] for i in cluster],
                "sample_faces": [table.ids[i] for i in cluster[:samples]],
                "photo_count": len({table.paths[i] for i in cluster}),
            }
            for cluster in table.clusters[:limit]
        ]

    def faces_of_person(self, name: str) -> list[dict]:
        table = self.table()
        faces = [table.face(i) for i, n in enumerate(table.names) if n == name]
        if not faces:
            raise PersonNotFoundError(name)
        return sorted(faces, key=lambda f: (f["source"] != "named", f["path"]))

    def photos_of_person(self, name: str) -> list[str]:
        table = self.table()
        return sorted({table.paths[i] for i, n in enumerate(table.names) if n == name})

    def faces_in_photo(self, path: str) -> list[dict]:
        table = self.table()
        return [table.face(i) for i, p in enumerate(table.paths) if p == path and not table.ignored[i]]

    def ensure_photo_indexed(
        self, analyzer: FaceAnalyzer, images_path: str, path: str, index_file: str, include_hidden: bool = False
    ) -> None:
        """Adds the faces of a photo that is not in the face index yet (e.g. new since the
        last indexing run), so they can be shown and named right away. The next indexing
        run recomputes them anyway. Raises ImageNotFoundError."""
        files, _ = self._index_arrays()
        if path in {str(f) for f in files}:
            return
        with Image.open(resolve_image_path(images_path, path, include_hidden)) as image:
            faces = analyzer.analyze(image)
        if not faces:
            return
        with self._lock:
            if not self.faces_index.exists(FACES_COLLECTION):
                self.faces_index.create(FACES_COLLECTION)
            self.faces_index.add_batch(
                FACES_COLLECTION, [path] * len(faces), np.vstack([encode_face(f) for f in faces])
            )
            self.faces_index.save(FACES_COLLECTION, index_file)
