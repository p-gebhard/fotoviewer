import pytest
from PIL import Image, ImageOps

from fotoviewer.services.orientation import orientation, upright_box, upright_rgb


def _with_orientation(image: Image.Image, value: int) -> Image.Image:
    exif = Image.Exif()
    exif[0x0112] = value
    image.info["exif"] = exif.tobytes()
    image.getexif()[0x0112] = value
    return image


@pytest.mark.parametrize("value", range(1, 9))
def test_upright_box_matches_exif_transpose(value):
    # A white box on the stored pixels must land where exif_transpose puts those pixels.
    stored = Image.new("L", (40, 30))
    stored.paste(255, (5, 3, 17, 11))
    upright = ImageOps.exif_transpose(_with_orientation(stored, value))

    assert upright_box([5, 3, 17, 11], (40, 30), value) == list(upright.getbbox())


def test_orientation_and_upright_rgb(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("L", (30, 20)).save(tmp_path / "side.jpg", exif=exif.tobytes())
    Image.new("L", (30, 20)).save(tmp_path / "plain.jpg")

    with Image.open(tmp_path / "side.jpg") as side, Image.open(tmp_path / "plain.jpg") as plain:
        assert (orientation(side), orientation(plain)) == (6, 1)
        assert (upright_rgb(side).size, upright_rgb(side).mode) == ((20, 30), "RGB")
        assert upright_rgb(plain).size == (30, 20)
