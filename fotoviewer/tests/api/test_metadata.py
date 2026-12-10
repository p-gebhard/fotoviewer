import pytest
from PIL import Image


def test_metadata_endpoint_returns_dimensions_and_format(client, tmp_path):
    Image.new("RGB", (10, 20)).save(tmp_path / "photo.jpg")

    response = client.get("/api/images/metadata", params={"path": "photo.jpg"})

    assert response.status_code == 200
    body = response.json()
    assert body["width"] == 10
    assert body["height"] == 20
    assert body["format"] == "JPEG"


def test_metadata_endpoint_404_for_missing_file(client):
    response = client.get("/api/images/metadata", params={"path": "missing.jpg"})

    assert response.status_code == 404


def test_metadata_endpoint_blocks_path_traversal(client):
    response = client.get("/api/images/metadata", params={"path": "../../etc/passwd"})

    assert response.status_code == 404


def test_metadata_contains_file_system_path_and_folder(client, tmp_path):
    from PIL import Image

    (tmp_path / "sub dir").mkdir()
    Image.new("RGB", (10, 10)).save(tmp_path / "sub dir" / "a.jpg")
    Image.new("RGB", (10, 10)).save(tmp_path / "root.jpg")

    data = client.get("/api/images/metadata", params={"path": "sub dir/a.jpg"}).json()
    assert data["full_path"] == str((tmp_path / "sub dir" / "a.jpg").resolve())
    assert data["folder"] == "sub dir"
    assert client.get("/api/images/metadata", params={"path": "root.jpg"}).json()["folder"] == ""


@pytest.mark.parametrize(("language", "label"), [("en", "Path"), ("de", "Pfad")])
def test_detail_page_shows_file_system_path(client, tmp_path, language, label):
    from PIL import Image

    (tmp_path / "sub dir").mkdir()
    Image.new("RGB", (10, 10)).save(tmp_path / "sub dir" / "a.jpg")

    html = client.get("/image", params={"path": "sub dir/a.jpg"}).text

    assert f"<dt>{label}</dt>" in html
    assert str((tmp_path / "sub dir" / "a.jpg").resolve()) in html
    assert 'href="/folders?path=sub%20dir"' in html
