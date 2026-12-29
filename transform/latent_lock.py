from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy

from transform.scene_inpainting import InpaintWindow

_PATCH = 16


def editable_patches(mask: numpy.ndarray) -> numpy.ndarray:
    height, width = mask.shape[:2]
    return cv2.resize(mask.astype(numpy.float32), (width // _PATCH, height // _PATCH),
                      interpolation=cv2.INTER_AREA) > 0


def _bounds(start: int, length: int, count: int, limit: int, scale: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    edges = start + length * (0.5 + (numpy.arange(count + 1) / count - 0.5) / scale)
    clipped = numpy.clip(edges, 0, limit)
    return numpy.floor(clipped[:-1]).astype(int), numpy.ceil(clipped[1:]).astype(int)


@dataclass(frozen=True)
class LatentLock:
    locked: numpy.ndarray
    mixed: numpy.ndarray

    @classmethod
    def projected(cls, protected: numpy.ndarray, window: InpaintWindow, area: numpy.ndarray,
                  scale: float = 1.0) -> LatentLock:
        editable = editable_patches(area)
        if not protected.any():
            return cls(numpy.zeros_like(editable), numpy.zeros_like(editable))
        region = window.region
        left, right = _bounds(region.left, region.width, editable.shape[1], protected.shape[1], scale)
        top, bottom = _bounds(region.top, region.height, editable.shape[0], protected.shape[0], scale)
        summed = cv2.integral(protected.astype(numpy.uint8))
        strips = summed[bottom] - summed[top]
        locked = strips[:, right] > strips[:, left]
        return cls(locked, locked & editable)
