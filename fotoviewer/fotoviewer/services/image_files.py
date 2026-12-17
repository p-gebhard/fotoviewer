import os
import time
from pathlib import Path

# HEIC/HEIF (iPhone photos) are read via pillow-heif, registered in fotoviewer/__init__.py.
IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".heic", ".heif"]
# Where deleted duplicates are moved; never indexed or shown, even with include_hidden.
TRASH_DIRNAME = ".duplicates"

_CACHE_TTL_SECONDS = 60
_cache: dict[tuple[str, bool], tuple[float, list[str]]] = {}


class ImageNotFoundError(Exception):
    pass


def is_excluded_name(name: str, include_hidden: bool = False) -> bool:
    """Whether a single file or folder name is excluded from the library: hidden names
    (starting with ".") unless include_hidden, and the duplicates trash always."""
    return name == TRASH_DIRNAME or (name.startswith(".") and not include_hidden)


def is_excluded(relative_path: str, include_hidden: bool = False) -> bool:
    """Whether a path relative to the library lies in, or is, an excluded file/folder."""
    return any(is_excluded_name(part, include_hidden) for part in Path(relative_path).parts if part not in (".", ".."))


def _resolve_within_base(images_path: str, relative_path: str, include_hidden: bool) -> Path:
    base = Path(images_path).resolve()
    full_path = (base / relative_path).resolve()
    if not full_path.is_relative_to(base):
        raise ImageNotFoundError(relative_path)
    # Checked on the resolved path, so "a/../.hidden" or a symlink cannot get around it.
    if is_excluded(str(full_path.relative_to(base)), include_hidden):
        raise ImageNotFoundError(relative_path)
    return full_path


def resolve_image_path(images_path: str, relative_path: str, include_hidden: bool = False) -> Path:
    full_path = _resolve_within_base(images_path, relative_path, include_hidden)
    if not full_path.is_file():
        raise ImageNotFoundError(relative_path)
    return full_path


def resolve_directory_path(images_path: str, relative_path: str, include_hidden: bool = False) -> Path:
    full_path = _resolve_within_base(images_path, relative_path, include_hidden)
    if not full_path.is_dir():
        raise ImageNotFoundError(relative_path)
    return full_path


def resolve_or_create_directory_path(images_path: str, relative_path: str, include_hidden: bool = False) -> Path:
    full_path = _resolve_within_base(images_path, relative_path, include_hidden)
    full_path.mkdir(parents=True, exist_ok=True)
    return full_path


def invalidate(root: str) -> None:
    for include_hidden in (False, True):
        _cache.pop((root, include_hidden), None)


def find_image_paths(root: str, include_hidden: bool = False) -> list[str]:
    """All image files below root (absolute paths), without excluded files and folders
    (see is_excluded_name). Cached for a minute."""
    key = (root, include_hidden)
    cached = _cache.get(key)
    now = time.monotonic()
    if cached is not None and now - cached[0] < _CACHE_TTL_SECONDS:
        return cached[1]

    image_paths = _walk_image_paths(root, include_hidden)
    _cache[key] = (now, image_paths)
    return image_paths


def _walk_image_paths(root: str, include_hidden: bool) -> list[str]:
    image_paths = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not is_excluded_name(d, include_hidden)]
        for filename in filenames:
            if is_excluded_name(filename, include_hidden):
                continue
            if os.path.splitext(filename.lower())[-1] not in IMAGE_EXTENSIONS:
                continue
            image_paths.append(os.path.join(dirpath, filename))
    return image_paths


def folder_neighbours(
    images_path: str, relative_path: str, include_hidden: bool = False
) -> tuple[str | None, str | None]:
    """(previous, next) photo in the same folder, by file name, as relative paths; for
    browsing photo by photo when the photo was not opened from a list."""
    folder = os.path.dirname(relative_path)
    try:
        entries = os.scandir(os.path.join(images_path, folder))
    except OSError:
        return None, None
    with entries:
        names = sorted(
            entry.name
            for entry in entries
            if os.path.splitext(entry.name.lower())[1] in IMAGE_EXTENSIONS
            and not is_excluded_name(entry.name, include_hidden)
            and entry.is_file()
        )
    name = os.path.basename(relative_path)
    if name not in names:
        return None, None
    position = names.index(name)
    previous = names[position - 1] if position > 0 else None
    following = names[position + 1] if position + 1 < len(names) else None
    return tuple(os.path.join(folder, n) if n else None for n in (previous, following))
