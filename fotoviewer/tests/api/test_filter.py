import numpy as np
from PIL import Image

from fotoviewer.services.identity import INDIVIDUALS_COLLECTION
from fotoviewer.services.indexing.detection_indexer import DETECTIONS_COLLECTION


def unit(vec):
    return vec / np.linalg.norm(vec)


def test_search_page_without_criteria_lists_no_photos(client, fake_services, tmp_path):
    # Not the whole library (thousands of thumbnails) before anything was asked for.
    Image.new("RGB", (5, 5)).save(tmp_path / "a.jpg")
    fake_services["image_index"].add("image", "a.jpg", np.array([[1.0, 0.0]]))

    response = client.get("/search")

    assert response.status_code == 200
    assert "a.jpg" not in response.text
    assert 'class="active-filters"' not in response.text


def test_filter_links_redirect_to_the_search_page(client):
    response = client.get("/filter", params={"tag": "dog", "q": "a b"}, follow_redirects=False)
    assert response.status_code in (302, 307)
    assert response.headers["location"] == "/search?tag=dog&q=a+b"
    assert client.get("/filter", follow_redirects=False).headers["location"] == "/search"


def test_active_filters_can_be_removed_one_by_one(client, fake_services, tmp_path):
    (tmp_path / "Urlaub").mkdir()
    Image.new("RGB", (5, 5)).save(tmp_path / "Urlaub" / "a.jpg")
    fake_services["image_index"].add("image", "Urlaub/a.jpg", np.array([[1.0, 0.0]]))

    html = client.get("/search", params={"folder": "Urlaub", "year_from": "", "age_to": "3"}).text

    assert 'href="/search?age_to=3"' in html  # removes the folder
    assert 'href="/search?folder=Urlaub"' in html  # removes the age
    assert 'href="/search" class="chip"' in html  # clears all


def test_filter_page_filters_by_folder_query_param(client, fake_services, tmp_path):
    (tmp_path / "Urlaub").mkdir()
    Image.new("RGB", (5, 5)).save(tmp_path / "Urlaub" / "a.jpg")
    Image.new("RGB", (5, 5)).save(tmp_path / "b.jpg")
    fake_services["image_index"].add("image", "Urlaub/a.jpg", np.array([[1.0, 0.0]]))
    fake_services["image_index"].add("image", "b.jpg", np.array([[0.0, 1.0]]))

    response = client.get("/filter", params={"folder": "Urlaub"})

    assert "Urlaub/a.jpg" in response.text
    assert '"b.jpg"' not in response.text and ">b.jpg<" not in response.text


def test_filter_page_shows_hint_when_detections_not_indexed(client, fake_services):
    fake_services["individuals_index"].add(INDIVIDUALS_COLLECTION, "Rex", unit(np.array([[1.0, 0.0]])))

    response = client.get("/filter", params={"individual": "Rex"})

    assert response.status_code == 200
    assert "fotoviewer-index-detections" in response.text


def test_filter_page_filters_by_individual_when_detections_indexed(client, fake_services, tmp_path):
    Image.new("RGB", (5, 5)).save(tmp_path / "a.jpg")
    fake_services["image_index"].add("image", "a.jpg", np.array([[1.0, 0.0]]))
    fake_services["individuals_index"].add(INDIVIDUALS_COLLECTION, "Rex", unit(np.array([[1.0, 0.0]])))
    fake_services["detections_index"].add(DETECTIONS_COLLECTION, "a.jpg", unit(np.array([[1.0, 0.0]])))

    response = client.get("/filter", params={"individual": "Rex"})

    assert "a.jpg" in response.text
    assert "fotoviewer-index-detections" not in response.text


def test_filter_page_ignores_blank_year_query_params(client, fake_services, tmp_path):
    Image.new("RGB", (5, 5)).save(tmp_path / "a.jpg")
    fake_services["image_index"].add("image", "a.jpg", np.array([[1.0, 0.0]]))

    response = client.get("/search", params={"year_from": "", "year_to": "", "folder": ""})

    assert response.status_code == 200
    assert "a.jpg" not in response.text  # blank parameters are no criteria
