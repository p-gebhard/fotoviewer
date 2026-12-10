import numpy as np

from fotoviewer.services.indexing.index import Index
from fotoviewer.services.tags import TAG_DESCRIPTIONS, TagService, prompt
from tests.conftest import TEST_TAGS, FakeTagProcessor


def _index(rows):
    index = Index()
    index.create("image")
    if rows:
        index.add_batch("image", [f for f, _ in rows], np.array([v for _, v in rows], dtype=np.float32))
    return index


ROWS = [
    ("beach1.jpg", [0.9, 0.0]),
    ("beach2.jpg", [0.6, 0.0]),
    ("both.jpg", [0.7, 0.8]),
    ("dog.jpg", [0.0, 0.55]),
    ("nothing.jpg", [0.1, 0.2]),
]


def service(rows=ROWS, threshold=0.5):
    return TagService(FakeTagProcessor(), _index(rows), threshold, TEST_TAGS)


def test_tags_of_photo_most_certain_first():
    tags = service()
    assert tags.tags_of("both.jpg") == ["dog", "beach"]
    assert tags.tags_of("beach1.jpg") == ["beach"]
    assert tags.tags_of("nothing.jpg") == []
    assert tags.tags_of("unknown.jpg") == []


def test_photos_with_tag_most_certain_first():
    tags = service()
    assert tags.photos_with("beach") == ["beach1.jpg", "both.jpg", "beach2.jpg"]
    assert tags.photos_with("dog") == ["both.jpg", "dog.jpg"]
    assert tags.photos_with("unicorn") == []


def test_counts_only_tags_that_occur():
    assert service().tag_counts() == [{"key": "beach", "count": 3}, {"key": "dog", "count": 2}]
    assert service(threshold=0.85).tag_counts() == [{"key": "beach", "count": 1}]


def test_empty_index():
    tags = service(rows=[])
    assert tags.tag_counts() == [] and tags.photos_with("beach") == [] and tags.tags_of("a.jpg") == []


def test_text_features_computed_once_and_table_cached_until_index_changes():
    processor = FakeTagProcessor()
    calls = []
    original = processor.compute_text_features
    processor.compute_text_features = lambda text: calls.append(text) or original(text)
    index = _index(ROWS)
    tags = TagService(processor, index, 0.5, TEST_TAGS)

    first = tags.table()
    assert tags.table() is first
    assert calls == [prompt("a beach"), prompt("a dog")]

    index.add_batch("image", ["new.jpg"], np.array([[0.9, 0.0]], dtype=np.float32))
    assert tags.table() is not first
    assert "new.jpg" in tags.photos_with("beach")
    assert len(calls) == 2


def test_every_tag_has_a_translation():
    from fotoviewer.core.i18n import SUPPORTED_LANGUAGES, load_messages

    for language in SUPPORTED_LANGUAGES:
        messages = load_messages(language)
        assert all(f"tags.{key}" in messages for key in TAG_DESCRIPTIONS), language
