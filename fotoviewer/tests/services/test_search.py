from unittest.mock import MagicMock

import numpy as np
import pytest

from fotoviewer.services.indexing.index import Index
from fotoviewer.services.search import rank_by_text


def _setup():
    index = Index()
    index.create("image")
    index.add_batch(
        "image",
        ["a.jpg", "b.jpg", "c.jpg", "Urlaub/d.jpg"],
        np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7], [0.6, 0.8]], dtype=np.float32),
    )
    processor = MagicMock()
    processor.compute_text_features.return_value = np.array([[1.0, 0.0]])
    return processor, index


def test_ranks_all_photos_by_similarity():
    processor, index = _setup()
    assert [r["file"] for r in rank_by_text(processor, index, "sea")] == ["a.jpg", "c.jpg", "Urlaub/d.jpg", "b.jpg"]


def test_ranks_only_given_photos():
    processor, index = _setup()
    result = rank_by_text(processor, index, "sea", files=["b.jpg", "Urlaub/d.jpg", "missing.jpg"])
    assert [r["file"] for r in result] == ["Urlaub/d.jpg", "b.jpg"]
    assert rank_by_text(processor, index, "sea", files=[]) == []


def test_limit_and_folder_bonus():
    processor, index = _setup()
    assert len(rank_by_text(processor, index, "sea", limit=2)) == 2
    plain = {r["file"]: r["score"] for r in rank_by_text(processor, index, "sea")}
    boosted = {r["file"]: r["score"] for r in rank_by_text(processor, index, "urlaub")}
    assert boosted["Urlaub/d.jpg"] == pytest.approx(plain["Urlaub/d.jpg"] + 0.1)
    assert boosted["c.jpg"] == pytest.approx(plain["c.jpg"])


def test_empty_index():
    processor = MagicMock()
    index = Index()
    assert rank_by_text(processor, index, "sea") == []
    processor.compute_text_features.assert_not_called()
