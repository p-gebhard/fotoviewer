"""Photos are analysed upright, the way they are shown: many cameras store a portrait
photo as landscape pixels plus an EXIF orientation, and boxes found on the stored pixels
would be rotated against the displayed photo."""

from PIL import Image, ImageOps

ORIENTATION_TAG = 0x0112


def upright_rgb(image: Image.Image) -> Image.Image:
    return ImageOps.exif_transpose(image).convert("RGB")


def orientation(image: Image.Image) -> int:
    value = image.getexif().get(ORIENTATION_TAG, 1)
    return value if isinstance(value, int) and 1 <= value <= 8 else 1


def _upright_point(x: float, y: float, width: int, height: int, value: int) -> tuple[float, float]:
    # Where pixel corner (x, y) of the stored width x height image ends up after
    # ImageOps.exif_transpose for EXIF orientation value.
    return {
        1: (x, y),
        2: (width - x, y),
        3: (width - x, height - y),
        4: (x, height - y),
        5: (y, x),
        6: (height - y, x),
        7: (height - y, width - x),
        8: (y, width - x),
    }[value]


def upright_box(bbox: list[float], size: tuple[int, int], value: int) -> list[float]:
    """Converts a box [x1, y1, x2, y2] on the stored pixels (size = stored width, height)
    into the coordinates of the upright photo."""
    x1, y1 = _upright_point(bbox[0], bbox[1], *size, value)
    x2, y2 = _upright_point(bbox[2], bbox[3], *size, value)
    return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
