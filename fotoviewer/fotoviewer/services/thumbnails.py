import hashlib
import os
from pathlib import Path

from PIL import Image, ImageOps

from fotoviewer.services.face_recognition import load_upright, parse_face_id
from fotoviewer.services.image_files import resolve_image_path

THUMBNAIL_DIRNAME = "thumbnails"
THUMBNAIL_SIZE = 400


def get_thumbnail(
    images_path: str, cache_dir: str, relative_path: str, size: int = THUMBNAIL_SIZE, include_hidden: bool = False
) -> Path:
    """Returns the path of a cached JPEG thumbnail (longest side <= size), creating it on
    first access. The cache key includes mtime and size of the original, so a modified
    photo automatically gets a fresh thumbnail. Raises ImageNotFoundError."""
    full_path = resolve_image_path(images_path, relative_path, include_hidden)
    stat = full_path.stat()
    key = hashlib.sha1(f"{relative_path}|{stat.st_mtime_ns}|{stat.st_size}|{size}".encode()).hexdigest()

    thumb_path = Path(cache_dir) / key[:2] / f"{key}.jpg"
    if thumb_path.exists():
        return thumb_path

    thumb_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(full_path) as image:
        image = ImageOps.exif_transpose(image)
        image.thumbnail((size, size))
        if image.mode != "RGB":
            image = image.convert("RGB")
        tmp_path = thumb_path.with_suffix(f".{os.getpid()}.tmp")
        image.save(tmp_path, "JPEG", quality=85)
    os.replace(tmp_path, thumb_path)
    return thumb_path


FACE_THUMBNAIL_SIZE = 160
# Space around the face box, relative to its size, so the crop shows the whole head.
FACE_MARGIN = 0.4


def get_face_thumbnail(
    images_path: str, cache_dir: str, face: str, size: int = FACE_THUMBNAIL_SIZE, include_hidden: bool = False
) -> Path:
    """Cached square JPEG crop of a face (see face_recognition.face_id). Raises
    ImageNotFoundError, ValueError for malformed ids."""
    relative_path, (x, y, w, h) = parse_face_id(face)
    full_path = resolve_image_path(images_path, relative_path, include_hidden)
    stat = full_path.stat()
    key = hashlib.sha1(f"face|{face}|{stat.st_mtime_ns}|{stat.st_size}|{size}".encode()).hexdigest()

    thumb_path = Path(cache_dir) / "faces" / key[:2] / f"{key}.jpg"
    if thumb_path.exists():
        return thumb_path

    thumb_path.parent.mkdir(parents=True, exist_ok=True)
    side = max(w, h) * (1 + 2 * FACE_MARGIN)
    with Image.open(full_path) as image:
        # Decode only as large as needed for the crop to have `size` pixels.
        full_long_side = max(image.size)
        upright, scale = load_upright(image, max_side=max(size, round(full_long_side * size / max(side, 1) * 1.5)))
    cx, cy, half = (x + w / 2) * scale, (y + h / 2) * scale, side * scale / 2
    box = (
        max(0, round(cx - half)),
        max(0, round(cy - half)),
        min(upright.width, round(cx + half)),
        min(upright.height, round(cy + half)),
    )
    crop = upright.crop(box)
    crop.thumbnail((size, size))
    tmp_path = thumb_path.with_suffix(f".{os.getpid()}.tmp")
    crop.save(tmp_path, "JPEG", quality=85)
    os.replace(tmp_path, thumb_path)
    return thumb_path
