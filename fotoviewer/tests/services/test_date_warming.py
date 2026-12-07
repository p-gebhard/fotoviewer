import time

import pytest
from PIL import ExifTags, Image

from fotoviewer.services import date_warming
from fotoviewer.services.date_cache import DateCache
from fotoviewer.services.date_warming import dates_being_read, new_status


def make_photo(path, taken="2024:01:02 03:04:05"):
    exif = Image.Exif()
    exif.get_ifd(ExifTags.IFD.Exif)[0x9003] = taken
    Image.new("RGB", (4, 4)).save(path, exif=exif.tobytes())


@pytest.fixture
def photos(tmp_path):
    names = [f"p{i}.jpg" for i in range(30)]
    for name in names:
        make_photo(tmp_path / name)
    return names


def test_missing_and_parallel_warm_with_progress(tmp_path, photos):
    cache = DateCache(str(tmp_path / "dates.json"))
    assert cache.missing(photos) == photos

    progress = []
    cache.warm(str(tmp_path), [*photos, "deleted.jpg"], on_progress=lambda d, t: progress.append((d, t)))

    assert cache.missing(photos) == []
    assert progress[-1] == (31, 31) and len(progress) == 31
    assert all(cache.get(str(tmp_path), p) == "2024:01:02 03:04:05" for p in photos)


def test_warm_saves_periodically(tmp_path, photos, monkeypatch):
    monkeypatch.setattr("fotoviewer.services.date_cache.SAVE_EVERY", 10)
    saves = []
    cache = DateCache(str(tmp_path / "dates.json"))
    original_save = cache.save
    monkeypatch.setattr(cache, "save", lambda: saves.append(1) or original_save())
    cache.warm(str(tmp_path), photos)
    assert len(saves) == 3
    assert (tmp_path / "dates.json").exists()


def test_few_missing_dates_render_right_away(tmp_path, photos):
    status, lock = new_status(), __import__("threading").Lock()
    assert dates_being_read(DateCache(), str(tmp_path), photos, status, lock) is None
    assert not status["running"]


def test_many_missing_dates_are_read_in_background(tmp_path, photos, monkeypatch):
    monkeypatch.setattr(date_warming, "BACKGROUND_FROM", 10)
    cache = DateCache()
    status, lock = new_status(), __import__("threading").Lock()

    progress = dates_being_read(cache, str(tmp_path), photos, status, lock)
    assert progress == {"done": 0, "total": 30}

    deadline = time.time() + 10
    while status["running"]:
        assert time.time() < deadline
        time.sleep(0.01)
    assert cache.missing(photos) == []
    assert dates_being_read(cache, str(tmp_path), photos, status, lock) is None
