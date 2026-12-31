from __future__ import annotations

import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import cv2

from sharedkernel.config_provider import ConfigProvider
from transform.staged_transform import (DEPICTED_DIR_NAME, PLAN_FILE_NAME, depict_stage,
                                        depicted_path, encode_stage)
from transform.transform_config import (CharacterLoraConfig, CleanupConfig, DepthPaintingConfig, DescriptionConfig,
                                        MatchingConfig, RenderingConfig, SegmentationConfig, TransformPaths)
from transform.warm_models import WarmModels

_SEED_STEP = 1000
_JPEG_QUALITY = 93


class NoPeopleError(ValueError):
    pass


class UnreadablePhotoError(ValueError):
    pass


@dataclass(frozen=True)
class TransformSettings:
    paths: TransformPaths
    segmentation: SegmentationConfig
    description: DescriptionConfig
    matching: MatchingConfig
    rendering: RenderingConfig
    depth: DepthPaintingConfig
    cleanup: CleanupConfig
    loras: CharacterLoraConfig

    @classmethod
    def from_config_provider(cls, provider: ConfigProvider) -> "TransformSettings":
        return cls(
                paths=TransformPaths.from_config_provider(provider),
                segmentation=SegmentationConfig.from_config_provider(provider),
                description=DescriptionConfig.from_config_provider(provider),
                matching=MatchingConfig.from_config_provider(provider),
                rendering=RenderingConfig.from_config_provider(provider),
                depth=DepthPaintingConfig.from_config_provider(provider),
                cleanup=CleanupConfig.from_config_provider(provider),
                loras=CharacterLoraConfig.from_config_provider(provider),
        )

    def warm_models(self, on_step: Callable[[int, int], None]) -> WarmModels:
        return WarmModels.loaded(self.paths.weights_dir, self.segmentation, self.rendering, self.depth, self.loras,
                                 on_step)


def rendering_for_version(rendering: RenderingConfig, version: int) -> RenderingConfig:
    return replace(rendering, seed=rendering.seed + (version - 1) * _SEED_STEP)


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
        settings = self._settings
        shutil.rmtree(work_dir / DEPICTED_DIR_NAME, ignore_errors=True)
        depict_stage(input_dir, work_dir, settings.paths.weights_dir, settings.loras,
                     rendering_for_version(settings.rendering, version), settings.depth, settings.cleanup,
                     self._warm, on_person)
        for photo in input_dir.iterdir():
            depicted = cv2.imread(str(depicted_path(work_dir, photo.stem)))
            cv2.imwrite(str(target), depicted, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])
