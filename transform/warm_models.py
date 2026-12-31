from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from reference_builder.background_remover import BackgroundRemover
from sharedkernel.logger import get_logger
from transform.head_locator import HeadLocator
from transform.lama_inpainter import LamaInpainter
from transform.person_detector import PersonDetector
from transform.qwen_painter import QwenDepthPainter, QwenPromptEncoder
from transform.transform_config import (CharacterLoraConfig, DepthPaintingConfig, RenderingConfig,
                                        SegmentationConfig)

LOGGER = get_logger("transform.warm_models")


@dataclass(frozen=True)
class WarmModels:
    detector: PersonDetector
    head_locator: HeadLocator
    inpainter: LamaInpainter
    encoder: QwenPromptEncoder
    painter: QwenDepthPainter
    remover: BackgroundRemover

    @classmethod
    def loaded(cls, weights_dir: Path, segmentation: SegmentationConfig, rendering: RenderingConfig,
               depth: DepthPaintingConfig, loras: CharacterLoraConfig,
               on_step: Callable[[int, int], None]) -> "WarmModels":
        loaders = {
            "painter": lambda: QwenDepthPainter(rendering, depth, loras.characters),
            "encoder": lambda: QwenPromptEncoder(rendering),
            "detector": lambda: PersonDetector(segmentation),
            "head_locator": lambda: HeadLocator(rendering),
            "inpainter": lambda: LamaInpainter(weights_dir, rendering.device),
            "remover": lambda: BackgroundRemover(depth.matte_model, depth.matte_on_cpu),
        }
        models = {}
        for position, (name, load) in enumerate(loaders.items(), start=1):
            on_step(position, len(loaders))
            models[name] = load()
            LOGGER.info("warm model ready: name=%s step=%d/%d", name, position, len(loaders))
        return cls(**models)
