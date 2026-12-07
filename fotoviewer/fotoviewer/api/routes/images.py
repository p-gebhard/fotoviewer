import os

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from fotoviewer.api.dependencies import get_settings
from fotoviewer.api.errors import not_found_as_http_404
from fotoviewer.core.config import Settings
from fotoviewer.services.image_files import IMAGE_EXTENSIONS, resolve_image_path

router = APIRouter()


@router.get("/images/{path:path}")
def image_file(path: str, settings: Settings = Depends(get_settings)) -> FileResponse:
    """Serves an original photo of the library. Only image files, and only those that are
    part of the library (not hidden ones unless FOTOVIEWER_INCLUDE_HIDDEN, never the
    duplicates trash) — unlike a plain static mount, which would serve any file."""
    if os.path.splitext(path.lower())[1] not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=404, detail="Image not found")
    with not_found_as_http_404("Image not found"):
        full_path = resolve_image_path(settings.images_path, path, settings.include_hidden)
    return FileResponse(full_path)
