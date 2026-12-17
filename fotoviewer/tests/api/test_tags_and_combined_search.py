from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

PHOTOS = {"beach.jpg": [0.9, 0.0], "dog.jpg": [0.0, 0.9], "plain.jpg": [0.1, 0.1]}


@pytest.fixture
def library(tmp_path, fake_services):
    for name in PHOTOS:
        Image.new("RGB", (20, 20)).save(tmp_path / name)
    fake_services["image_index"].add_batch("image", list(PHOTOS), np.array(list(PHOTOS.values()), dtype=np.float32))
    return tmp_path


@pytest.mark.parametrize(("language", "label"), [("en", "Beach"), ("de", "Strand")])
def test_detail_page_shows_tags_as_links(client, library, language, label):
    html = client.get("/image", params={"path": "beach.jpg"}).text
    assert f'<a class="tag-chip" href="/search?tag=beach">{label}</a>' in html
    assert "tag-chip" not in client.get("/image", params={"path": "plain.jpg"}).text


def test_filter_by_tag_with_counts(client, library):
    html = client.get("/filter", params={"tag": "dog"}).text
    assert '<option value="dog" selected>Dog (1)</option>' in html
    assert "dog.jpg" in html and "beach.jpg" not in html


def test_combined_search_filters_then_ranks(client, library, fake_services):
    processor = fake_services["image_processor"]
    processor.compute_text_features = MagicMock(return_value=np.array([[0.0, 1.0]]))  # "looks like a dog"

    html = client.get("/filter", params={"q": "a dog"}).text
    assert html.index("dog.jpg") < html.index("plain.jpg") < html.index("beach.jpg")
    assert "best matching “a dog”" in html
    assert 'value="a dog"' in html

    # With a tag filter, only beach photos are ranked.
    html = client.get("/filter", params={"q": "a dog", "tag": "beach"}).text
    assert "beach.jpg" in html and "dog.jpg" not in html


def test_search_page_has_filters_and_the_example_photo_search(client, library):
    html = client.get("/search").text
    assert '<select name="tag"' in html
    assert 'id="upload_btn"' in html
    assert 'class="search-hints"' not in html  # no lists of people or tags before searching
