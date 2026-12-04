import numpy as np
import pytest
from PIL import Image

from fotoviewer.services.face_recognition import (
    DetectedFace,
    decode_faces,
    encode_face,
    face_id,
    load_upright,
    parse_face_id,
)


@pytest.mark.parametrize("path", ["a.jpg", "Urlaub 2024/IMG#1.jpg", "x/y/z.png"])
def test_face_id_roundtrip(path):
    box = (10, 20, 30, 40)
    assert parse_face_id(face_id(path, box)) == (path, box)


@pytest.mark.parametrize("value", ["a.jpg", "a.jpg#1,2,3", "#1,2,3,4", "a.jpg#1,2,x,4"])
def test_parse_face_id_rejects_malformed_ids(value):
    with pytest.raises(ValueError):
        parse_face_id(value)


def test_encode_decode_roundtrip():
    embedding = np.random.default_rng(0).normal(size=128).astype(np.float32)
    rows = np.vstack(
        [encode_face(DetectedFace((1, 2, 3, 4), embedding)), encode_face(DetectedFace((5, 6, 7, 8), -embedding))]
    )

    embeddings, boxes = decode_faces(rows)

    assert np.allclose(embeddings[0], embedding) and np.allclose(embeddings[1], -embedding)
    assert boxes.tolist() == [[1, 2, 3, 4], [5, 6, 7, 8]]


def test_load_upright_scales_and_applies_exif_orientation(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6  # rotated 90° clockwise: stored landscape, displayed portrait
    Image.new("RGB", (4000, 3000)).save(tmp_path / "a.jpg", exif=exif.tobytes())

    with Image.open(tmp_path / "a.jpg") as image:
        upright, scale = load_upright(image, max_side=800)

    assert upright.size == (600, 800)
    assert scale == pytest.approx(600 / 3000)
