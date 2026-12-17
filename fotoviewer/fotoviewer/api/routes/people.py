from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse

from fotoviewer.api.dependencies import get_date_cache_from_request, get_settings
from fotoviewer.api.dependencies import get_people_service_from_request as get_people_service
from fotoviewer.api.errors import not_found_as_http_404
from fotoviewer.core.config import Settings
from fotoviewer.schemas.people import AssignFacesRequest, BirthDateRequest, FaceIdsRequest, RenamePersonRequest
from fotoviewer.services.ages import age_on_photo, photos_by_age
from fotoviewer.services.date_cache import DateCache
from fotoviewer.services.indexing.face_indexer import FACES_INDEX_FILENAME
from fotoviewer.services.individuals_store import list_individuals
from fotoviewer.services.people import PeopleService, PersonNotFoundError
from fotoviewer.services.thumbnails import THUMBNAIL_DIRNAME, get_face_thumbnail

router = APIRouter()


def _known_face_ids(people: PeopleService, face_ids: list[str]) -> list[str]:
    known = set(people.table().ids)
    unknown = [fid for fid in face_ids if fid not in known]
    if unknown:
        raise HTTPException(status_code=404, detail=f"Unknown face: {unknown[0]}")
    return face_ids


def people_tabs(request: Request, current: str, people: list | None = None, suggestions: list | None = None) -> dict:
    """The tab bar of the "People & animals" section: the current tab and each tab's count."""
    service = request.app.state.people_service
    settings = request.app.state.settings
    return {
        "current": current,
        "people": len(people if people is not None else service.people()),
        "suggestions": len(suggestions if suggestions is not None else service.suggestions()),
        "individuals": len(list_individuals(settings.index_dir, request.app.state.individuals_index)),
    }


@router.get("/people", response_class=HTMLResponse)
def people_page(request: Request, tab: str = "people", people: PeopleService = Depends(get_people_service)):
    """Named people, or with tab=suggestions the face clusters still to be named."""
    tab = "suggestions" if tab == "suggestions" else "people"
    named = people.people()
    suggestions = people.suggestions()
    return request.app.state.templates.TemplateResponse(
        request,
        "people.html",
        {
            "active_page": "people",
            "tab": tab,
            "people_tabs": people_tabs(request, tab, named, suggestions),
            "faces_indexed": people.is_indexed(),
            "people": named,
            "suggestions": suggestions,
        },
    )


@router.get("/person", response_class=HTMLResponse)
def person_page(
    request: Request,
    name: str,
    settings: Settings = Depends(get_settings),
    people: PeopleService = Depends(get_people_service),
    date_cache: DateCache = Depends(get_date_cache_from_request),
):
    try:
        faces = people.faces_of_person(name)
    except PersonNotFoundError:
        raise HTTPException(status_code=404, detail="Person not found") from None
    birth = people.store.birth_date(name)
    return request.app.state.templates.TemplateResponse(
        request,
        "person.html",
        {
            "active_page": "people",
            "name": name,
            "faces": faces,
            "photos": people.photos_of_person(name),
            "birth_date": birth.iso() if birth else "",
            # With a birth date, photos are grouped by the person's age on them.
            "age_groups": photos_by_age(people, date_cache, settings.images_path, name, birth) if birth else None,
        },
    )


@router.put("/api/people/{name}/birth-date")
def set_birth_date(name: str, body: BirthDateRequest, people: PeopleService = Depends(get_people_service)) -> dict:
    try:
        people.store.set_birth_date(name, body.parsed())
    except PersonNotFoundError:
        raise HTTPException(status_code=404, detail="Person not found") from None
    return {"status": "ok"}


@router.get("/faces/thumbnail")
def face_thumbnail(id: str, settings: Settings = Depends(get_settings)) -> FileResponse:
    try:
        with not_found_as_http_404("Face not found"):
            path = get_face_thumbnail(
                settings.images_path,
                str(Path(settings.index_dir) / THUMBNAIL_DIRNAME),
                id,
                include_hidden=settings.include_hidden,
            )
    except ValueError:
        raise HTTPException(status_code=404, detail="Face not found") from None
    except OSError:
        raise HTTPException(status_code=415, detail="Image could not be read") from None
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-cache"})


@router.get("/api/images/faces")
def faces_in_photo(
    request: Request,
    path: str,
    settings: Settings = Depends(get_settings),
    people: PeopleService = Depends(get_people_service),
    date_cache: DateCache = Depends(get_date_cache_from_request),
) -> dict:
    """Faces of a photo with their person (and the person's age on the photo, if their
    birth date is known); photos not indexed yet are analyzed now."""
    try:
        with not_found_as_http_404("Image not found"):
            people.ensure_photo_indexed(
                request.app.state.face_analyzer,
                settings.images_path,
                path,
                str(Path(settings.index_dir) / FACES_INDEX_FILENAME),
                settings.include_hidden,
            )
    except OSError:
        raise HTTPException(status_code=415, detail="Image could not be read") from None
    faces = people.faces_in_photo(path)
    for face in faces:
        birth = people.store.birth_date(face["name"]) if face["name"] else None
        face["age"] = age_on_photo(birth, date_cache, settings.images_path, path)
    return {"faces": faces}


@router.post("/api/faces/assign")
def assign_faces(body: AssignFacesRequest, people: PeopleService = Depends(get_people_service)) -> dict:
    people.store.assign(_known_face_ids(people, body.face_ids), body.name)
    return {"status": "ok"}


@router.post("/api/faces/reject")
def reject_faces(body: AssignFacesRequest, people: PeopleService = Depends(get_people_service)) -> dict:
    """ "Not this person": the faces are no longer named or recognized as body.name."""
    people.store.reject(_known_face_ids(people, body.face_ids), body.name)
    return {"status": "ok"}


@router.post("/api/faces/ignore")
def ignore_faces(body: FaceIdsRequest, people: PeopleService = Depends(get_people_service)) -> dict:
    people.store.ignore(_known_face_ids(people, body.face_ids))
    return {"status": "ok"}


@router.patch("/api/people/{name}")
def rename_person(name: str, body: RenamePersonRequest, people: PeopleService = Depends(get_people_service)) -> dict:
    try:
        people.store.rename_person(name, body.name)
    except PersonNotFoundError:
        raise HTTPException(status_code=404, detail="Person not found") from None
    return {"status": "ok"}


@router.delete("/api/people/{name}")
def delete_person(name: str, people: PeopleService = Depends(get_people_service)) -> dict:
    try:
        people.store.delete_person(name)
    except PersonNotFoundError:
        raise HTTPException(status_code=404, detail="Person not found") from None
    return {"status": "ok"}
