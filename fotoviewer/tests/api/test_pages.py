def test_index_route_renders_template(client):
    response = client.get("/search")

    assert response.status_code == 200
    assert 'id="text_query"' in response.text


def test_static_files_are_served(client):
    response = client.get("/static/main.css")

    assert response.status_code == 200


def test_image_detail_page_renders_metadata(client, tmp_path):
    from PIL import Image

    Image.new("RGB", (10, 20)).save(tmp_path / "photo.jpg")

    response = client.get("/image", params={"path": "photo.jpg"})

    assert response.status_code == 200
    assert "photo.jpg" in response.text
    assert "10 × 20" in response.text


def test_image_detail_page_404_for_missing_file(client):
    response = client.get("/image", params={"path": "missing.jpg"})

    assert response.status_code == 404


def test_image_detail_page_offers_folder_neighbours_and_timeline_link(client, tmp_path):
    import json
    import re

    from PIL import ExifTags, Image

    (tmp_path / "trip").mkdir()
    exif = Image.Exif()
    exif.get_ifd(ExifTags.IFD.Exif)[0x9003] = "2023:05:02 10:00:00"
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        Image.new("RGB", (10, 20)).save(tmp_path / "trip" / name, exif=exif.tobytes())

    html = client.get("/image", params={"path": "trip/b.jpg"}).text

    detail = json.loads(re.search(r"const DETAIL_PAGE = (\{.*?\});", html, re.S)[1])
    assert detail["folderNeighbours"] == {"previous": "trip/a.jpg", "next": "trip/c.jpg"}
    assert "/timeline?year=2023&month=5#day-2023-05-02" in html
    assert 'id="previous_photo"' in html and 'id="next_photo"' in html
    assert "photo_navigation.js" in html


def test_pages_remember_the_photo_list_and_have_a_menu_toggle(client):
    html = client.get("/").text
    assert "photo_sequence.js" in html
    assert 'class="menu-toggle' in html and 'id="main_nav"' in html


def test_start_page_is_the_timeline(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code in (302, 307)
    assert response.headers["location"] == "/timeline"

    html = client.get("/").text
    assert 'href="/timeline" class="active"' in html
    assert 'href="/search"' in html


def test_image_detail_page_offers_known_names_for_tagging(client, fake_services, tmp_path):
    import json
    import re

    import numpy as np
    from PIL import Image

    from fotoviewer.services.identity import INDIVIDUALS_COLLECTION

    Image.new("RGB", (10, 20)).save(tmp_path / "photo.jpg")
    fake_services["individuals_index"].add(INDIVIDUALS_COLLECTION, "Luca", np.array([[1.0, 0.0]]), "dog")
    client.app.state.people_store.assign(["photo.jpg#1,2,3,4"], "Anna")

    html = client.get("/image", params={"path": "photo.jpg"}).text

    detail = json.loads(re.search(r"const DETAIL_PAGE = (\{.*?\});", html, re.S)[1])
    assert detail["individualNames"] == ["Luca"]
    assert detail["personNames"] == ["Anna"]
    assert "name_dialog.js" in html
