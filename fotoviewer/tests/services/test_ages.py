import numpy as np
from PIL import ExifTags, Image

from fotoviewer.services.ages import filter_by_age, photos_by_age
from fotoviewer.services.capture_dates import PartialDate
from fotoviewer.services.date_cache import DateCache
from fotoviewer.services.face_recognition import DetectedFace, encode_face, face_id
from fotoviewer.services.indexing.index import Index
from fotoviewer.services.people import PeopleService, PeopleStore, PersonNotFoundError

BOX = (1, 2, 30, 40)
EMBEDDING = np.ones(128, dtype=np.float32) / np.sqrt(128)


def make_photo(path, taken=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    if taken:
        exif.get_ifd(ExifTags.IFD.Exif)[0x9003] = taken
    Image.new("RGB", (4, 4)).save(path, exif=exif.tobytes())


def library(tmp_path):
    photos = {
        "a.jpg": "2019:08:01 10:00:00",  # 3 months old
        "b.jpg": "2020:06:01 10:00:00",  # 1 year
        "c.jpg": "2022:06:01 10:00:00",  # 3 years
        "d.jpg": "2019:01:10 10:00:00",  # before birth
        "e.jpg": None,  # undated
    }
    for name, taken in photos.items():
        make_photo(tmp_path / name, taken)
    index = Index()
    index.create("faces")
    index.add_batch("faces", list(photos), np.vstack([encode_face(DetectedFace(BOX, EMBEDDING)) for _ in photos]))
    store = PeopleStore()
    store.assign([face_id(p, BOX) for p in photos], "Lea")
    return PeopleService(index, store, 0.4), list(photos)


def test_photos_grouped_by_age(tmp_path):
    people, _ = library(tmp_path)
    groups = photos_by_age(people, DateCache(), str(tmp_path), "Lea", PartialDate(2019, 5, 1))
    assert [(g["group"], g["photos"]) for g in groups] == [
        (0, ["a.jpg"]),
        (1, ["b.jpg"]),
        (3, ["c.jpg"]),
        ("before_birth", ["d.jpg"]),
        ("unknown", ["e.jpg"]),
    ]


def test_filter_by_age_ranges(tmp_path):
    _, paths = library(tmp_path)
    birth = PartialDate(2019, 5, 1)
    assert filter_by_age(paths, birth, DateCache(), str(tmp_path), 0, 0) == ["a.jpg"]
    assert filter_by_age(paths, birth, DateCache(), str(tmp_path), 0, 1) == ["a.jpg", "b.jpg"]
    assert filter_by_age(paths, birth, DateCache(), str(tmp_path), 2, None) == ["c.jpg"]
    # Only the birth year known: on b.jpg (06/2020) she was between 5 and 17 months old.
    assert "b.jpg" in filter_by_age(paths, PartialDate(2019), DateCache(), str(tmp_path), 1, 1)
    assert "b.jpg" in filter_by_age(paths, PartialDate(2019), DateCache(), str(tmp_path), 0, 0)


def test_store_birth_dates(tmp_path):
    path = tmp_path / "people.json"
    store = PeopleStore(str(path))
    store.assign(["x.jpg#1,2,3,4"], "Lea")
    store.set_birth_date("Lea", PartialDate(2019, 5))
    assert PeopleStore(str(path)).birth_date("Lea") == PartialDate(2019, 5)

    store.rename_person("Lea", "Lea M.")
    assert store.birth_date("Lea") is None and store.birth_date("Lea M.") == PartialDate(2019, 5)
    store.set_birth_date("Lea M.", None)
    assert store.birth_dates() == {}

    store.set_birth_date("Lea M.", PartialDate(2019))
    store.delete_person("Lea M.")
    assert store.birth_dates() == {}

    import pytest

    with pytest.raises(PersonNotFoundError):
        store.set_birth_date("Nobody", PartialDate(2000))


def test_merging_people_keeps_target_birth_date():
    store = PeopleStore()
    store.assign(["a.jpg#1,2,3,4"], "Lea")
    store.assign(["b.jpg#1,2,3,4"], "Lea M.")
    store.set_birth_date("Lea", PartialDate(2018))
    store.set_birth_date("Lea M.", PartialDate(2019))
    store.rename_person("Lea", "Lea M.")
    assert store.birth_date("Lea M.") == PartialDate(2019)
