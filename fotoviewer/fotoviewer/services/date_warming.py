"""Reading capture dates in the background.

Pages that need the capture date of many photos (timeline, year filter) would block for
minutes on a large library whose dates have not been read yet (about 25 ms per photo on
first access). Instead they start reading in a background thread and show its progress;
once the cache is filled, they render normally.
"""

import threading

from fotoviewer.services.date_cache import DateCache

# Below this many missing dates, pages simply read them while rendering.
BACKGROUND_FROM = 200


def new_status() -> dict:
    return {"running": False, "done": 0, "total": 0}


def dates_being_read(
    date_cache: DateCache, images_path: str, relative_paths: list[str], status: dict, lock: threading.Lock
) -> dict | None:
    """Returns the progress ({"done", "total"}) while dates are being read in the
    background — starting that if many of the given photos have no date yet — or None
    if the page can render right away."""
    with lock:
        if status["running"]:
            return {"done": status["done"], "total": status["total"]}
        missing = date_cache.missing(relative_paths)
        if len(missing) < BACKGROUND_FROM:
            return None
        status.update(running=True, done=0, total=len(missing))

    def on_progress(done: int, total: int) -> None:
        status["done"], status["total"] = done, total

    def run() -> None:
        try:
            date_cache.warm(images_path, missing, on_progress)
            date_cache.save()
        finally:
            status["running"] = False

    threading.Thread(target=run, daemon=True).start()
    return {"done": 0, "total": len(missing)}
