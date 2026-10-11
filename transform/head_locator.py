from __future__ import annotations

from typing import Sequence

import cv2
import numpy
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from reference_builder.torch_device import resolve_device
from sharedkernel.logger import get_logger
from sharedkernel.utils.geometry import BoundingBox
from transform.transform_config import RenderingConfig

LOGGER = get_logger("transform.head_locator")

_BLANK = 255


_NESTING_RATIO = 0.8


def _area(box: BoundingBox) -> int:
    return max(0, box.width) * max(0, box.height)


def _nested(first: BoundingBox, second: BoundingBox) -> bool:
    shared = _area(BoundingBox(left=max(first.left, second.left), top=max(first.top, second.top),
                               right=min(first.right, second.right), bottom=min(first.bottom, second.bottom)))
    smaller = min(_area(first), _area(second))
    return smaller > 0 and shared >= _NESTING_RATIO * smaller


def _union(boxes: Sequence[BoundingBox]) -> BoundingBox:
    return BoundingBox(left=min(box.left for box in boxes), top=min(box.top for box in boxes),
                       right=max(box.right for box in boxes), bottom=max(box.bottom for box in boxes))


def head_box(candidates: Sequence[tuple[float, BoundingBox]], width: int, height: int, max_height_ratio: float,
             max_area_ratio: float) -> BoundingBox | None:
    plausible = [(score, box) for score, box in candidates
                 if box.height <= max_height_ratio * height and _area(box) <= max_area_ratio * width * height]
    if not plausible:
        return None
    best = max(plausible, key=lambda candidate: candidate[0])[1]
    return _union([box for _, box in plausible if _nested(box, best)])


def isolated(image: numpy.ndarray, mask: numpy.ndarray, box: BoundingBox) -> numpy.ndarray:
    blanked = numpy.where(mask[:, :, None], image, _BLANK).astype(numpy.uint8)
    return blanked[box.top:box.bottom, box.left:box.right]


def on_white(character: numpy.ndarray) -> numpy.ndarray:
    alpha = character[:, :, 3:].astype(numpy.float32) / 255.0
    flattened = character[:, :, :3].astype(numpy.float32) * alpha + _BLANK * (1.0 - alpha)
    return numpy.clip(flattened, 0, 255).astype(numpy.uint8)


class HeadLocator:
    def __init__(self, rendering: RenderingConfig) -> None:
        self._rendering = rendering
        self._device = resolve_device(rendering.head_device)
        self._processor = AutoProcessor.from_pretrained(rendering.head_model_id)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
                rendering.head_model_id).to(self._device).eval()
        LOGGER.info("head locator loaded: model=%s device=%s", rendering.head_model_id, self._device)

    @torch.inference_mode()
    def _candidates(self, image: numpy.ndarray) -> list[tuple[float, BoundingBox]]:
        picture = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        inputs = self._processor(images=picture, text=self._rendering.head_prompt,
                                 return_tensors="pt").to(self._device)
        result = self._processor.post_process_grounded_object_detection(
                self._model(**inputs), inputs["input_ids"], threshold=self._rendering.head_threshold,
                text_threshold=self._rendering.head_threshold, target_sizes=[picture.size[::-1]])[0]
        found = []
        for score, coordinates in zip(result["scores"].cpu(), result["boxes"].cpu()):
            left, top, right, bottom = (int(round(value)) for value in coordinates.tolist())
            found.append((float(score), BoundingBox(left=max(0, left), top=max(0, top),
                                                    right=min(image.shape[1], right),
                                                    bottom=min(image.shape[0], bottom))))
        return found

    def head(self, image: numpy.ndarray) -> BoundingBox | None:
        return head_box(self._candidates(image), image.shape[1], image.shape[0],
                        self._rendering.head_max_height_ratio, self._rendering.head_max_area_ratio)
