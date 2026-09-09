from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy

from transform.transform_config import RenderingConfig

if TYPE_CHECKING:
    from transform.lama_inpainter import LamaInpainter


def _scale_within(image: numpy.ndarray, longest_side: int) -> float:
    return min(1.0, longest_side / max(image.shape[:2]))


def _resized(image: numpy.ndarray, scale: float, interpolation: int) -> numpy.ndarray:
    if scale == 1.0:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=interpolation)


def render_plate(inpainter: "LamaInpainter", photo: numpy.ndarray, people: numpy.ndarray,
                 rendering: RenderingConfig) -> numpy.ndarray:
    if not people.any():
        return photo.copy()
    scale = _scale_within(photo, rendering.plate_pixels)
    filled = inpainter.inpainted(
            _resized(photo, scale, cv2.INTER_AREA), _resized(people, scale, cv2.INTER_NEAREST))
    if scale == 1.0:
        return filled
    return cv2.resize(filled, (photo.shape[1], photo.shape[0]), interpolation=cv2.INTER_LANCZOS4)
