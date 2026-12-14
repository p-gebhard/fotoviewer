from PIL import Image


def test_thumbnail_returns_jpeg(client, tmp_path):
    Image.new("RGB", (800, 600)).save(tmp_path / "a.jpg")

    response = client.get("/thumbnails", params={"path": "a.jpg"})

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.headers["cache-control"] == "no-cache"


def test_thumbnail_404_for_missing_image(client):
    assert client.get("/thumbnails", params={"path": "missing.jpg"}).status_code == 404


def test_thumbnail_404_for_path_traversal(client):
    assert client.get("/thumbnails", params={"path": "../../etc/passwd"}).status_code == 404


def test_thumbnail_415_for_unreadable_image(client, tmp_path):
    (tmp_path / "broken.jpg").write_bytes(b"garbage")

    assert client.get("/thumbnails", params={"path": "broken.jpg"}).status_code == 415


def test_display_image_is_scaled_down_and_upright(client, tmp_path):
    from io import BytesIO

    from PIL import Image

    from fotoviewer.services.thumbnails import DISPLAY_SIZE

    exif = Image.Exif()
    exif[0x0112] = 6  # stored sideways: shown 90° turned
    Image.new("RGB", (3000, 2000), "red").save(tmp_path / "big.jpg", exif=exif.tobytes())

    response = client.get("/display", params={"path": "big.jpg"})

    assert response.status_code == 200
    shown = Image.open(BytesIO(response.content))
    assert shown.size == (round(2000 * DISPLAY_SIZE / 3000), DISPLAY_SIZE)  # upright, long side DISPLAY_SIZE


def test_display_image_of_a_small_photo_is_the_original(client, tmp_path):
    from PIL import Image

    Image.new("RGB", (800, 600), "blue").save(tmp_path / "small.jpg")

    response = client.get("/display", params={"path": "small.jpg"})

    assert response.status_code == 200
    assert response.content == (tmp_path / "small.jpg").read_bytes()


def test_display_image_only_serves_library_photos(client, tmp_path):
    (tmp_path / "notes.txt").write_text("secret")
    assert client.get("/display", params={"path": "notes.txt"}).status_code == 404
    assert client.get("/display", params={"path": "missing.jpg"}).status_code == 404
    assert client.get("/display", params={"path": "../outside.jpg"}).status_code == 404
