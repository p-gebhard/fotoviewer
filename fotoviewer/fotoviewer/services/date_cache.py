import json
import os
import stat as stat_module
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress

from PIL import Image

from fotoviewer.services.image_files import ImageNotFoundError, resolve_image_path
from fotoviewer.services.image_metadata import date_taken_from_exif

DATE_CACHE_FILENAME = "dates.json"
WARM_WORKERS = 8
SAVE_EVERY = 1000


class DateCache:
    """Persistent cache of the EXIF capture date per photo, keyed by relative path and
    validated against the file's mtime and size, so modified photos are re-read
    automatically. Without a cache_file it only caches in memory."""

    def __init__(self, cache_file: str | None = None, include_hidden: bool = False) -> None:
        self._cache_file = cache_file
        self._include_hidden = include_hidden
        self._entries: dict[str, list] = {}
        self._dirty = False
        self._lock = threading.Lock()
        if cache_file:
            try:
                with open(cache_file) as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    self._entries = data
            except OSError, ValueError:
                pass

    def get(self, images_path: str, relative_path: str) -> str | None:
        """Returns the EXIF date string ("YYYY:MM:DD HH:MM:SS") or None if the photo has
        no (readable) date. Raises ImageNotFoundError if the file does not exist."""
        full_path = resolve_image_path(images_path, relative_path, self._include_hidden)
        return self._read(full_path, relative_path, full_path.stat())

    def get_listed(self, images_path: str, full_path: str) -> str | None:
        """Like get, for a path as listed by image_files.find_image_paths (absolute, below
        images_path, excluded names already filtered out): skips resolving the path, which
        is most of the cost when the date is cached. Symlinks still take the checked way,
        so a link pointing out of the library is rejected as in get."""
        relative_path = os.path.relpath(full_path, images_path)
        try:
            stat = os.lstat(full_path)
        except FileNotFoundError:
            raise ImageNotFoundError(relative_path) from None
        if stat_module.S_ISLNK(stat.st_mode):
            return self.get(images_path, relative_path)
        if not stat_module.S_ISREG(stat.st_mode):
            raise ImageNotFoundError(relative_path)
        return self._read(full_path, relative_path, stat)

    def _read(self, full_path, relative_path: str, stat: os.stat_result) -> str | None:
        stamp = [stat.st_mtime_ns, stat.st_size]

        cached = self._entries.get(relative_path)
        if cached is not None and cached[:2] == stamp:
            return cached[2]

        try:
            with Image.open(full_path) as image:
                date_taken = date_taken_from_exif(image)
        except Exception:
            date_taken = None

        with self._lock:
            self._entries[relative_path] = [*stamp, date_taken]
            self._dirty = True
        return date_taken

    def missing(self, relative_paths) -> list[str]:
        """Paths without any cache entry (cheap: no file access). Entries of modified
        photos are re-read on access anyway, so this is a good measure of how much work
        reading the dates of these paths will be."""
        return [path for path in relative_paths if path not in self._entries]

    def warm(
        self,
        images_path: str,
        relative_paths,
        on_progress: Callable[[int, int], None] | None = None,
        workers: int = WARM_WORKERS,
    ) -> None:
        """Reads the dates of all given photos into the cache. Reading is mostly waiting
        for the disk, so several photos are read in parallel; the cache is saved every
        SAVE_EVERY photos, so progress survives an interruption."""
        relative_paths = list(relative_paths)
        total = len(relative_paths)

        def read(relative_path: str) -> None:
            with suppress(ImageNotFoundError):  # deleted since it was listed
                self.get(images_path, relative_path)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for done, _ in enumerate(pool.map(read, relative_paths), start=1):
                if on_progress:
                    on_progress(done, total)
                if done % SAVE_EVERY == 0:
                    self.save()

    def prune(self, keep: set[str]) -> None:
        with self._lock:
            stale = [path for path in self._entries if path not in keep]
            for path in stale:
                del self._entries[path]
            if stale:
                self._dirty = True

    def save(self) -> None:
        if not self._cache_file:
            return
        with self._lock:
            if not self._dirty:
                return
            os.makedirs(os.path.dirname(self._cache_file) or ".", exist_ok=True)
            tmp_path = self._cache_file + ".tmp"
            with open(tmp_path, "w") as f:
                json.dump(self._entries, f)
            os.replace(tmp_path, self._cache_file)
            self._dirty = False
