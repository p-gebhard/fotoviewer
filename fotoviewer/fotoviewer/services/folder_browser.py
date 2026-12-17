import os

from fotoviewer.services.image_files import IMAGE_EXTENSIONS, find_image_paths, is_excluded_name, resolve_directory_path


def list_folder(images_path: str, relative_path: str, include_hidden: bool = False) -> dict:
    relative_path = relative_path.strip("/")
    full_path = resolve_directory_path(images_path, relative_path, include_hidden)

    folders = []
    images = []
    for entry in sorted(os.listdir(full_path)):
        if is_excluded_name(entry, include_hidden):
            continue
        entry_path = full_path / entry
        if entry_path.is_dir():
            entry_relative_path = f"{relative_path}/{entry}" if relative_path else entry
            image_paths = find_image_paths(str(entry_path), include_hidden)
            cover = _cover(str(entry_path), image_paths)
            folders.append(
                {
                    "name": entry,
                    "path": entry_relative_path,
                    "image_count": len(image_paths),
                    "cover": f"{entry_relative_path}/{cover}" if cover else None,
                }
            )
        elif os.path.splitext(entry.lower())[-1] in IMAGE_EXTENSIONS:
            images.append(entry)

    breadcrumbs = []
    if relative_path:
        accumulated = []
        for part in relative_path.split("/"):
            accumulated.append(part)
            breadcrumbs.append({"name": part, "path": "/".join(accumulated)})

    return {
        "path": relative_path,
        "breadcrumbs": breadcrumbs,
        "folders": folders,
        "images": images,
    }


def _cover(folder: str, image_paths: list[str]) -> str | None:
    """The photo shown for a folder (path relative to it): its first photo by name, or if
    it has none of its own, the first one of its subfolders."""
    if not image_paths:
        return None
    own = [path for path in image_paths if os.path.dirname(path) == folder]
    return os.path.relpath(min(own or image_paths), folder)
