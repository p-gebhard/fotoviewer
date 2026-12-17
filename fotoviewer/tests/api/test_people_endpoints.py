import pytest
from PIL import Image

from fotoviewer.services.face_recognition import face_id

BOX = (20, 30, 50, 60)  # FakeFaceAnalyzer's fixed face box


@pytest.fixture
def photos(tmp_path):
    """Red photos show "Anna", blue ones "Ben" (see FakeFaceAnalyzer)."""
    for name, color in [("a.jpg", "red"), ("b.jpg", "red"), ("c.jpg", "red"), ("d.jpg", "blue"), ("e.jpg", "blue")]:
        Image.new("RGB", (200, 200), color).save(tmp_path / name)
    return ["a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg"]


def index_faces(client, photos):
    for photo in photos:
        assert client.get("/api/images/faces", params={"path": photo}).status_code == 200


def fid(path):
    return face_id(path, BOX)


def test_faces_in_photo_analyzes_unindexed_photo(client, photos):
    response = client.get("/api/images/faces", params={"path": "a.jpg"})
    assert response.status_code == 200
    (face,) = response.json()["faces"]
    assert face["id"] == fid("a.jpg") and face["box"] == list(BOX) and face["name"] is None


def test_faces_in_photo_404(client):
    assert client.get("/api/images/faces", params={"path": "missing.jpg"}).status_code == 404


def test_people_page_without_index_shows_hint(client):
    html = client.get("/people").text
    assert "fotoviewer-index-faces" in html


def test_suggestions_naming_and_recognition(client, photos):
    index_faces(client, photos)
    html = client.get("/people").text
    assert 'class="card suggestion"' not in html  # they have their own tab
    assert 'href="/people?tab=suggestions"' in html
    html = client.get("/people", params={"tab": "suggestions"}).text
    assert html.count('class="card suggestion"') == 2
    assert '<span class="tab-count">2</span>' in html

    assert client.post("/api/faces/assign", json={"face_ids": [fid("a.jpg")], "name": " Anna "}).status_code == 200

    faces = client.get("/api/images/faces", params={"path": "b.jpg"}).json()["faces"]
    assert faces[0]["name"] == "Anna" and faces[0]["source"] == "recognized"

    assert "Anna" in client.get("/people").text
    assert client.get("/people?tab=suggestions").text.count('class="card suggestion"') == 1

    person = client.get("/person", params={"name": "Anna"})
    assert person.status_code == 200
    assert person.text.count('class="face-tile') == 3


def test_reject_rename_delete(client, photos):
    index_faces(client, photos)
    client.post("/api/faces/assign", json={"face_ids": [fid("a.jpg")], "name": "Anna"})

    assert client.post("/api/faces/reject", json={"face_ids": [fid("b.jpg")], "name": "Anna"}).status_code == 200
    assert client.get("/api/images/faces", params={"path": "b.jpg"}).json()["faces"][0]["name"] is None

    assert client.patch("/api/people/Anna", json={"name": "Anna M."}).status_code == 200
    assert client.get("/person", params={"name": "Anna M."}).status_code == 200
    assert client.get("/person", params={"name": "Anna"}).status_code == 404

    assert client.delete("/api/people/Anna M.").status_code == 200
    assert client.delete("/api/people/Anna M.").status_code == 404


def test_ignore_hides_suggestion(client, photos):
    index_faces(client, photos)
    assert client.post("/api/faces/ignore", json={"face_ids": [fid("d.jpg"), fid("e.jpg")]}).status_code == 200
    assert client.get("/people?tab=suggestions").text.count('class="card suggestion"') == 1


@pytest.mark.parametrize(
    ("url", "body"),
    [
        ("/api/faces/assign", {"face_ids": ["nope.jpg#1,2,3,4"], "name": "X"}),
        ("/api/faces/ignore", {"face_ids": ["nope.jpg#1,2,3,4"]}),
    ],
)
def test_unknown_face_ids_are_rejected(client, photos, url, body):
    index_faces(client, photos)
    assert client.post(url, json=body).status_code == 404


@pytest.mark.parametrize("name", ["", "   ", "x" * 101])
def test_invalid_names_are_rejected(client, photos, name):
    index_faces(client, photos)
    response = client.post("/api/faces/assign", json={"face_ids": [fid("a.jpg")], "name": name})
    assert response.status_code == 422


def test_face_thumbnail(client, photos):
    response = client.get("/faces/thumbnail", params={"id": fid("a.jpg")})
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"


@pytest.mark.parametrize("face", ["missing.jpg#1,2,3,4", "a.jpg", "../../etc/passwd#1,2,3,4"])
def test_face_thumbnail_404(client, photos, face):
    assert client.get("/faces/thumbnail", params={"id": face}).status_code == 404


def test_filter_by_person(client, photos, fake_services):
    fake_services["image_index"].add_batch("image", photos, __import__("numpy").ones((len(photos), 2)))
    index_faces(client, photos)
    client.post("/api/faces/assign", json={"face_ids": [fid("d.jpg")], "name": "Ben"})

    html = client.get("/filter", params={"person": "Ben"}).text

    assert "d.jpg" in html and "e.jpg" in html and "a.jpg" not in html
    assert '<option value="Ben" selected>' in html


@pytest.mark.parametrize("language", ["en", "de"])
def test_pages_render_in_both_languages(client, photos, language):
    index_faces(client, photos)
    assert client.get("/people").status_code == 200
    html = client.get("/image", params={"path": "a.jpg"}).text
    assert ("Show people" if language == "en" else "Personen zeigen") in html


def test_dog_faces_are_not_shown_or_named(client, tmp_path, photos):
    Image.new("RGB", (200, 200), (0, 180, 0)).save(tmp_path / "dog.jpg")  # FakeFaceAnalyzer: green = dog face
    index_faces(client, photos)
    client.post("/api/faces/assign", json={"face_ids": [fid("a.jpg")], "name": "Anna"})

    assert client.get("/api/images/faces", params={"path": "dog.jpg"}).json()["faces"] == []
    assert "dog.jpg" not in client.get("/person", params={"name": "Anna"}).text
