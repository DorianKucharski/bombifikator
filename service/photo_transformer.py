from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable

import cv2

from service.transform_settings import TransformSettings
from transform.painting_plan import read_plan
from transform.staged_transform import (DEPICTED_DIR_NAME, PLAN_FILE_NAME, depict_stage,
                                        depicted_path, encode_stage)
from transform.warm_models import WarmModels

_JPEG_QUALITY = 93


class NoPeopleError(ValueError):
    pass


class UnreadablePhotoError(ValueError):
    pass


def warm_models(settings: TransformSettings, on_step: Callable[[int, int], None]) -> WarmModels:
    return WarmModels.loaded(settings.paths.weights_dir, settings.segmentation, settings.rendering, settings.depth,
                             settings.loras, on_step)


class PhotoTransformer:
    def __init__(self, settings: TransformSettings, warm: WarmModels) -> None:
        self._settings = settings
        self._warm = warm

    def describe(self, input_dir: Path, work_dir: Path) -> None:
        if (work_dir / PLAN_FILE_NAME).is_file():
            return
        if not any(cv2.imread(str(path)) is not None for path in input_dir.iterdir()):
            raise UnreadablePhotoError(f"unreadable photo in {input_dir}")
        settings = self._settings
        tasks = encode_stage(input_dir, work_dir, settings.paths, settings.segmentation, settings.description,
                             settings.matching, settings.rendering, settings.loras, settings.depth, self._warm)
        if not tasks:
            shutil.rmtree(work_dir)
            raise NoPeopleError(f"no person to replace in {input_dir}")

    def paint(self, input_dir: Path, work_dir: Path, version: int, target: Path,
              on_person: Callable[[int, int], None]) -> None:
        people = len(read_plan(work_dir / PLAN_FILE_NAME))
        settings = self._settings.for_version(version).for_people(people)
        shutil.rmtree(work_dir / DEPICTED_DIR_NAME, ignore_errors=True)
        depict_stage(input_dir, work_dir, settings.paths.weights_dir, settings.loras,
                     settings.rendering, settings.depth, settings.cleanup,
                     self._warm, on_person)
        for photo in input_dir.iterdir():
            depicted = cv2.imread(str(depicted_path(work_dir, photo.stem)))
            cv2.imwrite(str(target), depicted, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])
