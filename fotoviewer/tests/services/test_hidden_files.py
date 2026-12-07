import os

import numpy as np
import pytest
from PIL import Image

from fotoviewer.services import image_files
from fotoviewer.services.date_cache import DateCache
from fotoviewer.services.folder_browser import list_folder
from fotoviewer.services.image_files import (
    ImageNotFoundError,
    find_image_paths,
    is_excluded,
    resolve_directory_path,
    resolve_image_path,
)
from fotoviewer.services.indexing.batch import run_batch_indexing
from fotoviewer.services.indexing.index import Index
from fotoviewer.services.reindex import hide_excluded_entries
from fotoviewer.services.timeline import undated_photos


def make_image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 4)).save(path)


@pytest.fixture
def library(tmp_path):
    image_files._cache.clear()
    make_image(tmp_path / "visible.jpg")
    make_image(tmp_path / ".hidden.jpg")
    make_image(tmp_path / ".private" / "secret.jpg")
    make_image(tmp_path / "album" / ".sub" / "deep.jpg")
    make_image(tmp_path / ".duplicates" / "20260101-000000" / "dup.jpg")
    return tmp_path


def relative(paths, root):
    return sorted(os.path.relpath(p, root) for p in paths)


@pytest.mark.parametrize(
    ("path", "default", "with_hidden"),
    [
        ("a/b.jpg", False, False),
        (".hidden.jpg", True, False),
        (".private/secret.jpg", True, False),
        ("album/.sub/deep.jpg", True, False),
        (".duplicates/x/dup.jpg", True, True),  # the trash stays excluded
        ("a/../b.jpg", False, False),
    ],
)
def test_is_excluded(path, default, with_hidden):
    assert is_excluded(path) is default
    assert is_excluded(path, include_hidden=True) is with_hidden


def test_find_image_paths_respects_setting(library):
    assert relative(find_image_paths(str(library)), library) == ["visible.jpg"]
    assert relative(find_image_paths(str(library), include_hidden=True), library) == [
        ".hidden.jpg",
        ".private/secret.jpg",
        "album/.sub/deep.jpg",
        "visible.jpg",
    ]


@pytest.mark.parametrize("path", [".hidden.jpg", ".private/secret.jpg", "album/.sub/deep.jpg", "album/../.hidden.jpg"])
def test_hidden_files_cannot_be_opened_directly(library, path):
    with pytest.raises(ImageNotFoundError):
        resolve_image_path(str(library), path)
    assert resolve_image_path(str(library), path, include_hidden=True).is_file()


def test_trash_cannot_be_opened_even_with_include_hidden(library):
    for include_hidden in (False, True):
        with pytest.raises(ImageNotFoundError):
            resolve_image_path(str(library), ".duplicates/20260101-000000/dup.jpg", include_hidden)


def test_symlink_into_hidden_folder_is_blocked(library):
    (library / "link").symlink_to(library / ".private")
    with pytest.raises(ImageNotFoundError):
        resolve_image_path(str(library), "link/secret.jpg")
    with pytest.raises(ImageNotFoundError):
        resolve_directory_path(str(library), "link")


def test_folder_listing(library):
    listing = list_folder(str(library), "")
    assert [f["name"] for f in listing["folders"]] == ["album"]
    assert listing["folders"][0]["image_count"] == 0
    assert listing["images"] == ["visible.jpg"]

    listing = list_folder(str(library), "", include_hidden=True)
    assert [f["name"] for f in listing["folders"]] == [".private", "album"]  # never .duplicates
    assert listing["images"] == [".hidden.jpg", "visible.jpg"]

    with pytest.raises(ImageNotFoundError):
        list_folder(str(library), ".private")


@pytest.mark.parametrize(("include_hidden", "expected"), [(False, 1), (True, 4)])
def test_indexing_respects_setting(library, tmp_path_factory, include_hidden, expected):
    out = tmp_path_factory.mktemp("idx")
    result = run_batch_indexing(
        str(library),
        str(out),
        "image",
        "image.npz",
        "test",
        lambda image, rel: [(rel, np.ones((1, 2)))],
        include_hidden=include_hidden,
    )
    assert result["entries"] == expected


def test_switching_setting_off_removes_hidden_entries_on_next_run(library, tmp_path_factory):
    out = tmp_path_factory.mktemp("idx")
    extract = lambda image, rel: [(rel, np.ones((1, 2)))]  # noqa: E731
    run_batch_indexing(str(library), str(out), "image", "image.npz", "t", extract, include_hidden=True)
    result = run_batch_indexing(str(library), str(out), "image", "image.npz", "t", extract)
    assert result["entries"] == 1 and result["removed"] == 3


def test_hide_excluded_entries_filters_loaded_index():
    index = Index()
    index.create("image")
    index.add_batch("image", ["a.jpg", ".h/b.jpg", "c/.d.jpg"], np.ones((3, 2)))

    hide_excluded_entries(index, "image", include_hidden=True)
    assert index.num_features("image") == 3
    hide_excluded_entries(index, "image")
    assert [str(f) for f in index.files("image")] == ["a.jpg"]


def test_date_cache_and_timeline(library):
    assert undated_photos(str(library), DateCache()) == ["visible.jpg"]
    with pytest.raises(ImageNotFoundError):
        DateCache().get(str(library), ".hidden.jpg")
    assert DateCache(include_hidden=True).get(str(library), ".hidden.jpg") is None  # readable, just undated
