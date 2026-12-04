from typing import Annotated

from pydantic import AfterValidator, BaseModel, Field


def _clean_name(name: str) -> str:
    name = name.strip()
    if not name:
        raise ValueError("name must not be empty")
    return name


PersonName = Annotated[str, Field(max_length=100), AfterValidator(_clean_name)]


class FaceIdsRequest(BaseModel):
    face_ids: list[str] = Field(min_length=1, max_length=10_000)


class AssignFacesRequest(FaceIdsRequest):
    name: PersonName


class RenamePersonRequest(BaseModel):
    name: PersonName
