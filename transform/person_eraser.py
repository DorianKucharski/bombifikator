from __future__ import annotations

from typing import Iterable

import cv2
import numpy

from transform.person_models import PersonInstance


def _odd(value: int) -> int:
    return value if value % 2 == 1 else value + 1


def dilated(mask: numpy.ndarray, dilation_ratio: float) -> numpy.ndarray:
    radius = max(3, int(round(max(mask.shape) * dilation_ratio)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(radius), _odd(radius)))
    return cv2.dilate(mask.astype(numpy.uint8), kernel)


def people_mask(shape: tuple[int, int], people: Iterable[PersonInstance], dilation_ratio: float) -> numpy.ndarray:
    mask = numpy.zeros(shape, dtype=numpy.uint8)
    for person in people:
        mask |= dilated(person.mask, dilation_ratio)
    return mask
