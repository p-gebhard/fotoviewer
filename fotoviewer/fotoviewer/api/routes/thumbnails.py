import os
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from fotoviewer.api.dependencies import get_settings
from fotoviewer.api.errors import not_found_as_http_404
from fotoviewer.core.config import Settings
from fotoviewer.services.image_files import IMAGE_EXTENSIONS
from fotoviewer.services.thumbnails import THUMBNAIL_DIRNAME, get_display_image, get_thumbnail

router = APIRouter()


@router.get("/thumbnails")
def thumbnail(path: str, settings: Settings = Depends(get_settings)) -> FileResponse:
    try:
        with not_found_as_http_404("Image not found"):
            thumb_path = get_thumbnail(
                settings.images_path,
                str(Path(settings.index_dir) / THUMBNAIL_DIRNAME),
                path,
                include_hidden=settings.include_hidden,
            )
    except OSError:
        raise HTTPException(status_code=415, detail="Image could not be read") from None
    # no-cache = the browser revalidates via ETag, so a modified photo never shows a stale thumbnail.
    return FileResponse(thumb_path, media_type="image/jpeg", headers={"Cache-Control": "no-cache"})


@router.get("/display")
def display_image(path: str, settings: Settings = Depends(get_settings)) -> FileResponse:
    """The photo as shown on the detail page: at most DISPLAY_SIZE pixels on the long side
    (see thumbnails.get_display_image); /images/... serves the original."""
    if os.path.splitext(path.lower())[1] not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=404, detail="Image not found")
    try:
        with not_found_as_http_404("Image not found"):
            image_path = get_display_image(
                settings.images_path,
                str(Path(settings.index_dir) / THUMBNAIL_DIRNAME),
                path,
                include_hidden=settings.include_hidden,
            )
    except OSError:
        raise HTTPException(status_code=415, detail="Image could not be read") from None
    return FileResponse(image_path, headers={"Cache-Control": "no-cache"})
