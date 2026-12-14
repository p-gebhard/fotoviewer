from collections.abc import Callable
from typing import Any

import numpy as np

from fotoviewer.services.indexing.batch import ProgressCallback, draft, run_batch_indexing
from fotoviewer.services.orientation import upright_rgb

IMAGE_COLLECTION = "image"
IMAGE_INDEX_FILENAME = "image.npz"
# JPEGs are decoded at reduced size (at least this many pixels per side) instead of full
# resolution: the embedding model only sees 224 px, and decoding dominates indexing time.
IMAGE_DRAFT_SIZE = 448


class Indexer:
    def __init__(self, feature_extractor: Callable[[Any], np.ndarray], model_key: str = "") -> None:
        self._feature_extractor = feature_extractor
        self._model_key = model_key

    def index_folder(
        self,
        images_path: str,
        output_path: str,
        full: bool = False,
        on_progress: ProgressCallback | None = None,
        include_hidden: bool = False,
    ) -> dict:
        result = run_batch_indexing(
            images_path,
            output_path,
            IMAGE_COLLECTION,
            IMAGE_INDEX_FILENAME,
            "Indexing images",
            lambda image, rel_path: [(rel_path, self._feature_extractor(upright_rgb(draft(image, IMAGE_DRAFT_SIZE))))],
            model_key=self._model_key,
            full=full,
            on_progress=on_progress,
            include_hidden=include_hidden,
        )
        print(
            f"Image index: {result['entries']} images "
            f"({result['processed']} processed, {result['reused']} unchanged, {result['removed']} removed)"
        )
        return result
