from __future__ import annotations

import cv2
import numpy
from ultralytics import YOLO

from reference_builder.torch_device import resolve_device
from sharedkernel.logger import get_logger
from sharedkernel.utils.geometry import BoundingBox
from transform.person_models import PersonInstance
from transform.depth_estimator import DepthEstimator
from transform.person_selection import DetectedPerson, completed, in_foreground, nearness
from transform.transform_config import SegmentationConfig

LOGGER = get_logger("transform.person_detector")

_PERSON_CLASS_NAME = "person"


def _to_full_size_mask(raw_mask: numpy.ndarray, height: int, width: int) -> numpy.ndarray:
    resized = cv2.resize(raw_mask.astype(numpy.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
    return resized.astype(bool)


def _to_box(raw_box: numpy.ndarray, width: int, height: int) -> BoundingBox:
    left, top, right, bottom = (int(round(value)) for value in raw_box)
    return BoundingBox(
            left=max(0, left),
            top=max(0, top),
            right=min(width, right),
            bottom=min(height, bottom),
    )


class PersonDetector:
    def __init__(self, config: SegmentationConfig) -> None:
        self._config = config
        self._device = resolve_device(config.device)
        self._model = YOLO(config.model_id)
        self._depth = DepthEstimator(config.depth_model_id, self._device)
        LOGGER.info("segmentation model loaded: model=%s device=%s", config.model_id, self._device)

    def _detections(self, image: numpy.ndarray) -> tuple[DetectedPerson, ...]:
        height, width = image.shape[:2]
        result = self._model.predict(
                image, conf=min(self._config.candidate_confidence, self._config.confidence_threshold),
                device=self._device, retina_masks=True, verbose=False)[0]
        if result.masks is None:
            return ()
        return tuple(
                DetectedPerson(box=_to_box(raw_box, width, height), mask=_to_full_size_mask(raw_mask, height, width),
                               confidence=float(confidence))
                for raw_mask, raw_box, class_id, confidence in zip(
                        result.masks.data.cpu().numpy(),
                        result.boxes.xyxy.cpu().numpy(),
                        result.boxes.cls.cpu().numpy(),
                        result.boxes.conf.cpu().numpy(),
                )
                if result.names[int(class_id)] == _PERSON_CLASS_NAME
        )

    def disparity(self, image: numpy.ndarray) -> numpy.ndarray:
        return self._depth.disparity(image)

    def detect(self, image: numpy.ndarray) -> tuple[PersonInstance, ...]:
        return self.detect_in(image, self.disparity(image))

    def detect_in(self, image: numpy.ndarray, disparity: numpy.ndarray) -> tuple[PersonInstance, ...]:
        height, width = image.shape[:2]
        candidates = self._detections(image)
        minimum_area = self._config.min_person_area_ratio * height * width
        confident = tuple(
                person for person in candidates
                if person.confidence >= self._config.confidence_threshold and person.pixel_area >= minimum_area
        )
        whole = completed(confident, candidates, self._config.mask_containment, self._config.max_mask_growth)
        closeness = nearness(whole, disparity) if whole else ()
        chosen = in_foreground(whole, closeness, self._config.foreground_height_ratio,
                               self._config.foreground_area_ratio, self._config.foreground_depth_ratio)
        LOGGER.info("people detected: confident=%d grown=%d foreground=%d nearness=%s", len(confident),
                    sum(1 for before, after in zip(confident, whole) if after.pixel_area > before.pixel_area),
                    len(chosen), ", ".join(f"{near:.2f}" for near in closeness))
        ordered = sorted(chosen, key=lambda person: person.pixel_area, reverse=True)
        return tuple(
                PersonInstance(person_index=index, box=person.box, mask=person.mask, confidence=person.confidence)
                for index, person in enumerate(ordered)
        )
