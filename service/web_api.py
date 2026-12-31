from __future__ import annotations

import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any, Callable, MutableMapping, Protocol

from fastapi import Depends, FastAPI, HTTPException, Request, Response

from service.photo_library import PhotoLibrary, is_photo_id, new_photo_id
from service.photo_record import PhotoRecord
from service.pod_state import PodStatus

MAX_PHOTO_BYTES = 15 * 1024 * 1024
MAX_LISTED_PHOTOS = 60
_JPEG_START = b"\xff\xd8\xff"
_JPEG_MEDIA_TYPE = "image/jpeg"
_IMAGE_CACHE_HEADERS = {"Cache-Control": "private, max-age=31536000, immutable"}


class SharedStorage(Protocol):
    def reload(self) -> None: ...

    def commit(self) -> None: ...


@dataclass(frozen=True)
class ServiceBackend:
    library: PhotoLibrary
    storage: SharedStorage
    live_records: MutableMapping[str, dict[str, Any]]
    start_transform: Callable[[str], None]
    wake_pod: Callable[[], None]
    pod_status: Callable[[], PodStatus]
    clock: Callable[[], float] = time.time
    files_in_use: Lock = field(default_factory=Lock)

    def refreshed_record(self, photo_id: str) -> PhotoRecord | None:
        with self.files_in_use:
            self.storage.reload()
            return self.library.record(photo_id)

    def refreshed_records(self) -> tuple[PhotoRecord, ...]:
        with self.files_in_use:
            self.storage.reload()
            return self.library.records()

    def file_content(self, path: Path) -> bytes | None:
        with self.files_in_use:
            if not path.is_file():
                self.storage.reload()
            return path.read_bytes() if path.is_file() else None


def _newest(saved: PhotoRecord | None, live: PhotoRecord | None) -> PhotoRecord | None:
    known = [record for record in (saved, live) if record is not None]
    return max(known, key=lambda record: record.changed_at, default=None)


def _live_record(backend: ServiceBackend, photo_id: str) -> PhotoRecord | None:
    fields = backend.live_records.get(photo_id)
    return PhotoRecord.from_dict(fields) if fields else None


def _required_record(backend: ServiceBackend, photo_id: str) -> PhotoRecord:
    if not is_photo_id(photo_id):
        raise HTTPException(status_code=404, detail="photo_not_found")
    live = _live_record(backend, photo_id)
    if live is not None and live.settled(backend.clock()).is_running:
        return live
    record = _newest(backend.refreshed_record(photo_id), live)
    if record is None:
        raise HTTPException(status_code=404, detail="photo_not_found")
    return record.settled(backend.clock())


def _queue(backend: ServiceBackend, record: PhotoRecord) -> dict[str, Any]:
    backend.live_records[record.photo_id] = record.to_dict()
    backend.start_transform(record.photo_id)
    return record.to_dict()


def create_web_api(backend: ServiceBackend) -> FastAPI:
    access_key = backend.library.access_key()
    backend.storage.commit()

    def require_key(request: Request) -> None:
        presented = request.headers.get("authorization", "").removeprefix("Bearer ")
        if not secrets.compare_digest(presented.encode(), access_key.encode()):
            raise HTTPException(status_code=401, detail="wrong_key")

    api = FastAPI(dependencies=[Depends(require_key)], docs_url=None, redoc_url=None, openapi_url=None)

    @api.get("/api/pod")
    def pod() -> dict[str, Any]:
        return {**backend.pod_status().to_dict(), "now": backend.clock()}

    @api.post("/api/pod/wake", status_code=202)
    def wake() -> dict[str, Any]:
        backend.wake_pod()
        return {"accepted": True}

    @api.get("/api/photos")
    def photos() -> list[dict[str, Any]]:
        records = backend.refreshed_records()[:MAX_LISTED_PHOTOS]
        live = {photo_id: PhotoRecord.from_dict(fields) for photo_id, fields in backend.live_records.items()}
        now = backend.clock()
        return [_newest(record, live.get(record.photo_id)).settled(now).to_dict() for record in records]

    @api.post("/api/photos", status_code=202)
    async def add_photo(request: Request) -> dict[str, Any]:
        content = await request.body()
        if len(content) > MAX_PHOTO_BYTES:
            raise HTTPException(status_code=413, detail="photo_too_large")
        if not content.startswith(_JPEG_START):
            raise HTTPException(status_code=415, detail="jpeg_required")
        record = PhotoRecord.created(new_photo_id(), backend.clock())
        backend.library.add(record.photo_id, content, record)
        backend.storage.commit()
        return _queue(backend, record)

    @api.get("/api/photos/{photo_id}")
    def photo(photo_id: str) -> dict[str, Any]:
        return _required_record(backend, photo_id).to_dict()

    @api.post("/api/photos/{photo_id}/versions", status_code=202)
    def another_version(photo_id: str) -> dict[str, Any]:
        record = _required_record(backend, photo_id)
        if record.is_running:
            raise HTTPException(status_code=409, detail="photo_in_progress")
        return _queue(backend, record.queued_again(backend.clock()))

    def image(photo_id: str, version: int | None) -> Response:
        if not is_photo_id(photo_id):
            raise HTTPException(status_code=404, detail="photo_not_found")
        content = backend.file_content(
                backend.library.original_path(photo_id) if version is None
                else backend.library.version_path(photo_id, version))
        if content is None:
            raise HTTPException(status_code=404, detail="image_not_found")
        return Response(content, media_type=_JPEG_MEDIA_TYPE, headers=_IMAGE_CACHE_HEADERS)

    @api.get("/api/photos/{photo_id}/original")
    def original(photo_id: str) -> Response:
        return image(photo_id, None)

    @api.get("/api/photos/{photo_id}/versions/{version}")
    def painted_version(photo_id: str, version: int) -> Response:
        return image(photo_id, version)

    @api.delete("/api/photos/{photo_id}", status_code=204)
    def remove(photo_id: str) -> None:
        record = _required_record(backend, photo_id)
        if record.is_running:
            raise HTTPException(status_code=409, detail="photo_in_progress")
        backend.library.remove(photo_id)
        backend.storage.commit()
        backend.live_records.pop(photo_id, None)

    return api
