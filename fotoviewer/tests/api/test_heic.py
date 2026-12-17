"""iPhone photos (HEIC) are part of the library like JPEGs: listed, indexed, shown."""

import io

from PIL import Image

from fotoviewer.services.capture_dates import capture_date
from fotoviewer.services.date_cache import DateCache
from fotoviewer.services.enhance import edited_copy_path


def make_heic(path, size=(40, 30), taken="2023:05:02 10:00:00"):
    exif = Image.Exif()
    exif.get_ifd(0x8769)[0x9003] = taken  # DateTimeOriginal
    Image.new("RGB", size, "red").save(path, exif=exif.tobytes())


def test_heic_photos_are_listed_and_shown_as_jpeg(client, tmp_path):
    make_heic(tmp_path / "IMG_0001.HEIC")

    assert "/image?path=IMG_0001.HEIC" in client.get("/folders").text

    thumbnail = client.get("/thumbnails", params={"path": "IMG_0001.HEIC"})
    assert thumbnail.status_code == 200
    assert Image.open(io.BytesIO(thumbnail.content)).format == "JPEG"

    # Even small HEIC photos are converted: most browsers cannot show HEIC.
    display = client.get("/display", params={"path": "IMG_0001.HEIC"})
    assert display.status_code == 200
    with Image.open(io.BytesIO(display.content)) as image:
        assert (image.format, image.size) == ("JPEG", (40, 30))

    assert client.get("/images/IMG_0001.HEIC").status_code == 200
    assert client.get("/image", params={"path": "IMG_0001.HEIC"}).status_code == 200


def test_heic_capture_date_comes_from_exif(tmp_path):
    make_heic(tmp_path / "a.heic", taken="2021:12:24 18:30:00")

    capture = capture_date(DateCache(), str(tmp_path), "a.heic")

    assert capture.taken.isoformat() == "2021-12-24T18:30:00"


def test_edited_copy_of_heic_is_a_jpeg(tmp_path):
    assert edited_copy_path(tmp_path / "IMG_0001.HEIC").name == "IMG_0001_edited.jpg"
    assert edited_copy_path(tmp_path / "b.heif").name == "b_edited.jpg"
