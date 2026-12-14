import pytest
from PIL import Image


@pytest.fixture
def library(tmp_path):
    for path in ["visible.jpg", "sub dir/a b.jpg", ".hidden.jpg", ".private/secret.jpg"]:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (40, 30)).save(tmp_path / path)
    (tmp_path / "notes.txt").write_text("not an image")
    (tmp_path / ".duplicates").mkdir()
    Image.new("RGB", (40, 30)).save(tmp_path / ".duplicates" / "dup.jpg")
    return tmp_path


HIDDEN_URLS = [
    ("/images/.hidden.jpg", {}),
    ("/images/.private/secret.jpg", {}),
    ("/image", {"path": ".hidden.jpg"}),
    ("/thumbnails", {"path": ".private/secret.jpg"}),
    ("/api/images/metadata", {"path": ".hidden.jpg"}),
    ("/folders", {"path": ".private"}),
]


@pytest.mark.parametrize(("url", "params"), HIDDEN_URLS)
def test_hidden_files_are_not_served_by_default(client, library, url, params):
    assert client.get(url, params=params).status_code == 404


@pytest.mark.parametrize("include_hidden", [True])
@pytest.mark.parametrize(("url", "params"), HIDDEN_URLS)
def test_hidden_files_are_served_with_include_hidden(client, library, url, params):
    assert client.get(url, params=params).status_code == 200


@pytest.mark.parametrize("include_hidden", [False, True])
@pytest.mark.parametrize("url", ["/images/.duplicates/dup.jpg", "/images/notes.txt", "/images/../etc/passwd"])
def test_trash_non_images_and_traversal_are_never_served(client, library, url):
    assert client.get(url).status_code == 404


def test_original_is_served_with_encoded_path(client, library):
    response = client.get("/images/sub%20dir/a%20b.jpg")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"

    html = client.get("/image", params={"path": "sub dir/a b.jpg"}).text
    assert 'src="/display?path=sub%20dir/a%20b.jpg"' in html
    assert 'href="/images/sub%20dir/a%20b.jpg"' in html  # link to the original


@pytest.mark.parametrize(("include_hidden", "shown"), [(False, False), (True, True)])
def test_folder_page_lists_hidden_only_when_enabled(client, library, include_hidden, shown):
    html = client.get("/folders").text
    assert ("/folders?path=.private" in html) is shown
    assert "/folders?path=.duplicates" not in html
    assert "/folders?path=sub%20dir" in html
