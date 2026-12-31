from __future__ import annotations

from dataclasses import dataclass, replace

from sharedkernel.config_provider import ConfigProvider
from transform.transform_config import (CharacterLoraConfig, CleanupConfig, DepthPaintingConfig, DescriptionConfig,
                                        MatchingConfig, RenderingConfig, SegmentationConfig, TransformPaths)

_SEED_STEP = 1000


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

    def for_version(self, version: int) -> "TransformSettings":
        return replace(self, rendering=replace(self.rendering, seed=self.rendering.seed + (version - 1) * _SEED_STEP))

    def for_people(self, people: int) -> "TransformSettings":
        return self._with_whole_headgear() if people == 1 else self

    def _with_whole_headgear(self) -> "TransformSettings":
        return replace(self, depth=replace(self.depth, head_area_mask=True),
                       cleanup=replace(self.cleanup, during_depict=False))
