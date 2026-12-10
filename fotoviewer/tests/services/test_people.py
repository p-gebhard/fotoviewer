import json

import numpy as np
import pytest
from PIL import Image

from fotoviewer.services.face_recognition import DetectedFace, encode_face, face_id
from fotoviewer.services.indexing.face_indexer import FACES_COLLECTION
from fotoviewer.services.indexing.index import Index
from fotoviewer.services.people import PeopleService, PeopleStore, PersonNotFoundError, cluster_faces

RNG = np.random.default_rng(42)


def _unit(v):
    return (v / np.linalg.norm(v)).astype(np.float32)


# Two clearly different "people" and small variations of them.
ANNA, BEN = _unit(RNG.normal(size=128)), _unit(RNG.normal(size=128))


def _variant(base, noise=0.3):
    return _unit(base + noise * RNG.normal(size=128) / np.sqrt(128))


def _service(faces, threshold=0.4, store=None):
    """faces: list of (path, box, embedding)."""
    index = Index()
    index.create(FACES_COLLECTION)
    if faces:
        index.add_batch(
            FACES_COLLECTION,
            [p for p, _, _ in faces],
            np.vstack([encode_face(DetectedFace(box, emb)) for _, box, emb in faces]),
        )
    return PeopleService(index, store or PeopleStore(), threshold)


FACES = [
    ("a.jpg", (0, 0, 50, 50), ANNA),
    ("b.jpg", (0, 0, 50, 50), _variant(ANNA)),
    ("c.jpg", (0, 0, 50, 50), _variant(ANNA)),
    ("c.jpg", (100, 0, 50, 50), BEN),
    ("d.jpg", (0, 0, 50, 50), _variant(BEN)),
]
ID = [face_id(p, box) for p, box, _ in FACES]


def test_store_persists_decisions(tmp_path):
    path = tmp_path / "people.json"
    store = PeopleStore(str(path))
    store.assign([ID[0], ID[1]], "Anna")
    store.reject([ID[2]], "Anna")
    store.ignore([ID[3]])

    reloaded = PeopleStore(str(path))
    names, rejected, ignored, _ = reloaded.snapshot()
    assert names == {ID[0]: "Anna", ID[1]: "Anna"}
    assert rejected == {ID[2]: ["Anna"]}
    assert ignored == {ID[3]}
    assert reloaded.person_names() == ["Anna"]


def test_store_assign_lifts_ignore_and_rejection():
    store = PeopleStore()
    store.ignore([ID[0]])
    store.reject([ID[0]], "Anna")
    store.assign([ID[0]], "Anna")
    names, rejected, ignored, _ = store.snapshot()
    assert names == {ID[0]: "Anna"} and rejected == {} and ignored == set()


def test_store_rename_and_delete_person():
    store = PeopleStore()
    store.assign([ID[0]], "Anna")
    store.reject([ID[1]], "Anna")
    store.rename_person("Anna", "Anna M.")
    names, rejected, _, _ = store.snapshot()
    assert names == {ID[0]: "Anna M."} and rejected == {ID[1]: ["Anna M."]}

    store.delete_person("Anna M.")
    names, rejected, _, _ = store.snapshot()
    assert names == {} and rejected == {}
    with pytest.raises(PersonNotFoundError):
        store.delete_person("Anna M.")
    with pytest.raises(PersonNotFoundError):
        store.rename_person("Nobody", "X")


def test_store_ignores_corrupt_file(tmp_path):
    path = tmp_path / "people.json"
    path.write_text("{not json")
    assert PeopleStore(str(path)).snapshot()[0] == {}


def test_unnamed_faces_are_recognized_from_named_ones():
    service = _service(FACES)
    service.store.assign([ID[0]], "Anna")

    table = service.table()

    assert table.names[:3] == ["Anna", "Anna", "Anna"]
    assert table.sources[:3] == ["named", "recognized", "recognized"]
    assert table.scores[1] > 0.4
    assert table.names[3:] == [None, None]
    assert service.photos_of_person("Anna") == ["a.jpg", "b.jpg", "c.jpg"]


def test_rejected_name_is_not_recognized_again():
    service = _service(FACES)
    service.store.assign([ID[0]], "Anna")
    service.store.reject([ID[1]], "Anna")
    table = service.table()
    assert table.names[1] is None
    assert table.names[2] == "Anna"


def test_threshold_controls_recognition():
    service = _service(FACES, threshold=0.999)
    service.store.assign([ID[0]], "Anna")
    assert service.table().names[1] is None


def test_unknown_faces_are_suggested_as_clusters():
    service = _service(FACES)
    suggestions = service.suggestions()
    assert sorted(len(s["face_ids"]) for s in suggestions) == [2, 3]
    by_size = {len(s["face_ids"]): set(s["face_ids"]) for s in suggestions}
    assert by_size[3] == set(ID[:3]) and by_size[2] == set(ID[3:])

    service.store.ignore(ID[3:])
    assert [len(s["face_ids"]) for s in service.suggestions()] == [3]


def test_clustering_does_not_chain_different_people():
    # A gradual chain from Anna to Ben: neighbors are similar, the ends are not.
    chain = [_unit((1 - t) * ANNA + t * BEN) for t in np.linspace(0, 1, 9)]
    clusters = cluster_faces(np.vstack(chain), threshold=0.9)
    assert len(clusters) > 1
    assert not any(0 in c and 8 in c for c in clusters)


def test_people_overview_counts_photos_and_faces():
    service = _service(FACES)
    service.store.assign([ID[0]], "Anna")
    service.store.assign([ID[3]], "Ben")
    people = {p["name"]: p for p in service.people()}
    assert people["Anna"]["photo_count"] == 3 and people["Anna"]["face_count"] == 3
    assert people["Anna"]["sample_faces"][0] == ID[0]  # named faces first
    assert people["Ben"]["photo_count"] == 2


def test_faces_in_photo_and_of_person():
    service = _service(FACES)
    service.store.assign([ID[3]], "Ben")
    faces = service.faces_in_photo("c.jpg")
    assert [f["name"] for f in faces] == [None, "Ben"]
    assert faces[1]["box"] == [100, 0, 50, 50]
    assert [f["id"] for f in service.faces_of_person("Ben")] == [ID[3], ID[4]]
    with pytest.raises(PersonNotFoundError):
        service.faces_of_person("Nobody")


def test_table_is_cached_until_store_or_index_changes():
    service = _service(FACES)
    first = service.table()
    assert service.table() is first
    service.store.assign([ID[0]], "Anna")
    assert service.table() is not first


def test_ensure_photo_indexed_adds_faces_of_new_photos(tmp_path):
    class Analyzer:
        calls = 0

        def analyze(self, image):
            Analyzer.calls += 1
            return [DetectedFace((1, 2, 30, 40), ANNA)]

    Image.new("RGB", (100, 100)).save(tmp_path / "new.jpg")
    service = _service(FACES)
    index_file = tmp_path / "faces.npz"

    service.ensure_photo_indexed(Analyzer(), str(tmp_path), "new.jpg", str(index_file))
    service.ensure_photo_indexed(Analyzer(), str(tmp_path), "new.jpg", str(index_file))

    assert Analyzer.calls == 1
    assert [f["id"] for f in service.faces_in_photo("new.jpg")] == [face_id("new.jpg", (1, 2, 30, 40))]
    assert index_file.exists()


def test_empty_index():
    service = _service([])
    assert not service.is_indexed()
    assert service.people() == [] and service.suggestions() == []


def test_people_json_is_plain_readable_json(tmp_path):
    store = PeopleStore(str(tmp_path / "people.json"))
    store.assign([ID[0]], "Zoë")
    assert json.loads((tmp_path / "people.json").read_text(encoding="utf-8"))["names"] == {ID[0]: "Zoë"}


def test_non_human_faces_are_not_recognized_or_suggested_unless_named():
    dog = _variant(ANNA)  # looks like Anna to face recognition ...
    index = Index()
    index.create(FACES_COLLECTION)
    rows = [encode_face(DetectedFace(box, emb)) for _, box, emb in FACES]
    rows.append(encode_face(DetectedFace((0, 0, 50, 50), dog, human=0.0)))  # ... but is a dog
    index.add_batch(FACES_COLLECTION, [p for p, _, _ in FACES] + ["dog.jpg"], np.vstack(rows))
    service = PeopleService(index, PeopleStore(), 0.4, human_threshold=0.05)
    service.store.assign([ID[0]], "Anna")

    assert "dog.jpg" not in service.photos_of_person("Anna")
    assert service.faces_in_photo("dog.jpg") == []
    assert all(face_id("dog.jpg", (0, 0, 50, 50)) not in s["face_ids"] for s in service.suggestions())

    # Explicitly named by the user: then it counts.
    service.store.assign([face_id("dog.jpg", (0, 0, 50, 50))], "Rex")
    assert service.photos_of_person("Rex") == ["dog.jpg"]
