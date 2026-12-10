from typing import Annotated

from pydantic import AfterValidator, BaseModel, Field, field_validator

from fotoviewer.services.capture_dates import PartialDate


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


def _parse_birth_date(value: str | None) -> PartialDate | None:
    if value is None or not value.strip():
        return None
    return PartialDate.parse(value)  # ValueError -> 422


class BirthDateRequest(BaseModel):
    # "YYYY", "YYYY-MM" or "YYYY-MM-DD"; empty or null removes the birth date.
    birth_date: Annotated[str | None, Field(max_length=10)] = None

    def parsed(self) -> PartialDate | None:
        return _parse_birth_date(self.birth_date)

    @field_validator("birth_date")
    @classmethod
    def _validate(cls, value: str | None) -> str | None:
        _parse_birth_date(value)
        return value


class RenamePersonRequest(BaseModel):
    name: PersonName
