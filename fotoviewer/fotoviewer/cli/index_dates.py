import argparse
import os

from tqdm import tqdm

from fotoviewer.core.config import Settings
from fotoviewer.services.date_cache import DATE_CACHE_FILENAME, DateCache
from fotoviewer.services.reindex import warm_date_cache


def main() -> None:
    argparse.ArgumentParser(
        description="Read the capture dates of all photos into the date cache (timeline, year filter). "
        "Only photos that are new or modified since the last run are read."
    ).parse_args()

    settings = Settings()
    cache = DateCache(os.path.join(settings.index_dir, DATE_CACHE_FILENAME), include_hidden=settings.include_hidden)
    with tqdm(desc="Reading capture dates", unit="photo") as bar:

        def on_progress(done: int, total: int) -> None:
            bar.total = total
            bar.n = done
            bar.refresh()

        warm_date_cache(settings.images_path, cache, settings.include_hidden, on_progress)


if __name__ == "__main__":
    main()
