from __future__ import annotations

import json
import re
import secrets
import shutil
from pathlib import Path

from service.photo_record import PhotoRecord

ACCESS_KEY_FILE_NAME = "access_key"
_ACCESS_KEY_BYTES = 24
_PHOTOS_DIR_NAME = "photos"
_PHOTO_ID_BYTES = 8
_PHOTO_ID_PATTERN = re.compile(r"[0-9a-f]{16}")


def new_photo_id() -> str:
    return secrets.token_hex(_PHOTO_ID_BYTES)


def is_photo_id(candidate: str) -> bool:
    return _PHOTO_ID_PATTERN.fullmatch(candidate) is not None


class PhotoLibrary:
    def __init__(self, root: Path) -> None:
        self._root = root

    def access_key(self) -> str:
        path = self._root / ACCESS_KEY_FILE_NAME
        if not path.is_file():
            path.write_text(secrets.token_urlsafe(_ACCESS_KEY_BYTES), encoding="utf-8")
        return path.read_text(encoding="utf-8").strip()

    def directory(self, photo_id: str) -> Path:
        if not is_photo_id(photo_id):
            raise ValueError(f"invalid photo id: {photo_id!r}")
        return self._root / _PHOTOS_DIR_NAME / photo_id

    def input_dir(self, photo_id: str) -> Path:
        return self.directory(photo_id) / "input"

    def original_path(self, photo_id: str) -> Path:
        return self.input_dir(photo_id) / "photo.jpg"

    def work_dir(self, photo_id: str) -> Path:
        return self.directory(photo_id) / "work"

    def version_path(self, photo_id: str, version: int) -> Path:
        return self.directory(photo_id) / f"version_{version}.jpg"

    def _record_path(self, photo_id: str) -> Path:
        return self.directory(photo_id) / "record.json"

    def add(self, photo_id: str, content: bytes, record: PhotoRecord) -> None:
        self.input_dir(photo_id).mkdir(parents=True)
        self.original_path(photo_id).write_bytes(content)
        self.save(record)

    def save(self, record: PhotoRecord) -> None:
        self._record_path(record.photo_id).write_text(json.dumps(record.to_dict()), encoding="utf-8")

    def record(self, photo_id: str) -> PhotoRecord | None:
        path = self._record_path(photo_id)
        return PhotoRecord.from_dict(json.loads(path.read_text(encoding="utf-8"))) if path.is_file() else None

    def records(self) -> tuple[PhotoRecord, ...]:
        photos = self._root / _PHOTOS_DIR_NAME
        found = (self.record(path.name) for path in photos.iterdir() if is_photo_id(path.name)) \
            if photos.is_dir() else ()
        return tuple(sorted((record for record in found if record is not None),
                            key=lambda record: record.created_at, reverse=True))

    def remove(self, photo_id: str) -> None:
        shutil.rmtree(self.directory(photo_id), ignore_errors=True)
