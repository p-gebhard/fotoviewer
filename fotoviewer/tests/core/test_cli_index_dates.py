import json
import sys

from PIL import ExifTags, Image

from fotoviewer.cli import index_dates


def test_cli_fills_date_cache(tmp_path, monkeypatch):
    library, index_dir = tmp_path / "lib", tmp_path / "idx"
    library.mkdir()
    exif = Image.Exif()
    exif.get_ifd(ExifTags.IFD.Exif)[0x9003] = "2021:07:08 09:10:11"
    Image.new("RGB", (4, 4)).save(library / "a.jpg", exif=exif.tobytes())
    Image.new("RGB", (4, 4)).save(library / ".hidden.jpg", exif=exif.tobytes())
    monkeypatch.setenv("FOTOVIEWER_IMAGES_PATH", str(library))
    monkeypatch.setenv("FOTOVIEWER_INDEX_DIR", str(index_dir))
    monkeypatch.setattr(sys, "argv", ["fotoviewer-index-dates"])

    index_dates.main()

    cache = json.loads((index_dir / "dates.json").read_text())
    assert list(cache) == ["a.jpg"]
    assert cache["a.jpg"][2] == "2021:07:08 09:10:11"
