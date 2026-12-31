from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from typing import Any

LONGEST_SILENCE_SECONDS = 20 * 60


class PhotoStatus(StrEnum):
    QUEUED = "queued"
    DESCRIBING = "describing"
    PAINTING = "painting"
    DONE = "done"
    FAILED = "failed"


class PhotoFailure(StrEnum):
    NO_PEOPLE = "no_people"
    UNREADABLE = "unreadable"
    INTERNAL = "internal"


@dataclass(frozen=True)
class PhotoRecord:
    photo_id: str
    created_at: float
    changed_at: float
    status: PhotoStatus = PhotoStatus.QUEUED
    person: int = 0
    people: int = 0
    versions: int = 0
    failure: PhotoFailure | None = None

    @classmethod
    def created(cls, photo_id: str, now: float) -> "PhotoRecord":
        return cls(photo_id=photo_id, created_at=now, changed_at=now)

    @classmethod
    def from_dict(cls, fields: dict[str, Any]) -> "PhotoRecord":
        failure = fields.get("failure")
        return cls(**{**fields, "status": PhotoStatus(fields["status"]),
                      "failure": PhotoFailure(failure) if failure else None})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def is_running(self) -> bool:
        return self.status not in (PhotoStatus.DONE, PhotoStatus.FAILED)

    def settled(self, now: float) -> "PhotoRecord":
        is_abandoned = self.is_running and now - self.changed_at > LONGEST_SILENCE_SECONDS
        return replace(self, status=PhotoStatus.FAILED, failure=PhotoFailure.INTERNAL) if is_abandoned else self

    def queued_again(self, now: float) -> "PhotoRecord":
        return replace(self, status=PhotoStatus.QUEUED, person=0, failure=None, changed_at=now)

    def describing(self, now: float) -> "PhotoRecord":
        return replace(self, status=PhotoStatus.DESCRIBING, changed_at=now)

    def painting(self, person: int, people: int, now: float) -> "PhotoRecord":
        return replace(self, status=PhotoStatus.PAINTING, person=person, people=people, changed_at=now)

    def finished(self, now: float) -> "PhotoRecord":
        return replace(self, status=PhotoStatus.DONE, versions=self.versions + 1, changed_at=now)

    def failed(self, failure: PhotoFailure, now: float) -> "PhotoRecord":
        return replace(self, status=PhotoStatus.FAILED, failure=failure, changed_at=now)
