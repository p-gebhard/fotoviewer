import numpy as np
import pytest
from PIL import ExifTags, Image

from fotoviewer.services.face_recognition import face_id

BOX = (20, 30, 50, 60)  # FakeFaceAnalyzer's face box


def make_photo(path, taken=None, color="red"):
    path.parent.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    if taken:
        exif.get_ifd(ExifTags.IFD.Exif)[0x9003] = taken
    Image.new("RGB", (200, 200), color).save(path, exif=exif.tobytes())


@pytest.fixture
def lea(client, tmp_path, fake_services):
    """Lea (red photos) on a photo at 3 months, 1 year and 3 years."""
    photos = {"baby.jpg": "2019:08:01 10:00:00", "one.jpg": "2020:06:01 10:00:00", "three.jpg": "2022:06:01 10:00:00"}
    for name, taken in photos.items():
        make_photo(tmp_path / name, taken)
        client.get("/api/images/faces", params={"path": name})
    fake_services["image_index"].add_batch("image", list(photos), np.ones((3, 2)))
    client.post("/api/faces/assign", json={"face_ids": [face_id("baby.jpg", BOX)], "name": "Lea"})
    return list(photos)


def test_set_birth_date_and_validation(client, lea):
    assert client.put("/api/people/Lea/birth-date", json={"birth_date": "2019-05-01"}).status_code == 200
    assert client.put("/api/people/Lea/birth-date", json={"birth_date": "2019-13"}).status_code == 422
    assert client.put("/api/people/Nobody/birth-date", json={"birth_date": "2019"}).status_code == 404
    assert client.put("/api/people/Lea/birth-date", json={"birth_date": None}).status_code == 200


@pytest.mark.parametrize(("language", "group"), [("en", "Under 1 year"), ("de", "Unter 1 Jahr")])
def test_person_page_groups_by_age(client, lea, language, group):
    assert "age-group-title" not in client.get("/person", params={"name": "Lea"}).text
    client.put("/api/people/Lea/birth-date", json={"birth_date": "2019-05-01"})
    html = client.get("/person", params={"name": "Lea"}).text
    assert html.count('class="age-group-title"') == 3
    assert group in html
    assert 'value="2019-05-01"' in html


def test_faces_api_includes_age(client, lea):
    client.put("/api/people/Lea/birth-date", json={"birth_date": "2019-05-01"})
    (face,) = client.get("/api/images/faces", params={"path": "one.jpg"}).json()["faces"]
    assert face["name"] == "Lea"
    assert face["age"] == {"years": 1, "months": 1, "approx": False, "before_birth": False}


def test_filter_by_age(client, lea):
    html = client.get("/filter", params={"person": "Lea", "age_from": "0", "age_to": "1"}).text
    assert "set it on the person" in html  # no birth date yet: age range ignored
    assert "three.jpg" in html

    client.put("/api/people/Lea/birth-date", json={"birth_date": "2019-05"})
    html = client.get("/filter", params={"person": "Lea", "age_from": "0", "age_to": "1"}).text
    assert "baby.jpg" in html and "one.jpg" in html and "three.jpg" not in html
    assert "set it on the person" not in html


@pytest.mark.parametrize(
    ("language", "folder", "expected"),
    [
        ("de", "2007.08.19 Canyoning", "19.08.2007"),
        ("en", "2007.08.19 Canyoning", "2007-08-19"),
        ("de", "2007 Sommer", "2007"),
    ],
)
def test_detail_page_shows_date_from_folder(client, tmp_path, language, folder, expected):
    make_photo(tmp_path / folder / "a.jpg")
    html = client.get("/image", params={"path": f"{folder}/a.jpg"}).text
    assert expected in html
    assert ("aus dem Ordnernamen" if language == "de" else "from the folder name") in html


def test_detail_page_warns_about_conflicting_dates(client, tmp_path):
    make_photo(tmp_path / "2013 Peru" / "a.jpg", "2011:03:04 05:06:07")
    html = client.get("/image", params={"path": "2013 Peru/a.jpg"}).text
    assert "2011-03-04 05:06" in html
    assert "folder suggests 2013" in html
