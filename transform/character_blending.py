from __future__ import annotations

import cv2
import numpy

from sharedkernel.utils.geometry import BoundingBox

_ALPHA_CHANNEL = 3
_OPAQUE_THRESHOLD = 16
_SURROUNDING_REACH_RATIO = 0.25
_FOOT_BAND_RATIO = 0.08
_SHADOW_SPREAD = 1.3
_SHADOW_FLATNESS = 0.35


def _odd(value: int) -> int:
    return value if value % 2 == 1 else value + 1


def _surrounding_pixels(photo: numpy.ndarray, box: BoundingBox) -> numpy.ndarray:
    height, width = photo.shape[:2]
    reach = max(1, int(box.shorter_side * _SURROUNDING_REACH_RATIO))
    top, bottom = max(0, box.top - reach), min(height, box.bottom + reach)
    left, right = max(0, box.left - reach), min(width, box.right + reach)
    region = photo[top:bottom, left:right]
    inside_box = numpy.zeros(region.shape[:2], dtype=bool)
    inside_box[box.top - top:box.bottom - top, box.left - left:box.right - left] = True
    return region[~inside_box].astype(numpy.float32)


def toned_into_scene(character: numpy.ndarray, photo: numpy.ndarray, box: BoundingBox,
                     strength: float) -> numpy.ndarray:
    opaque = character[:, :, _ALPHA_CHANNEL] > _OPAQUE_THRESHOLD
    surroundings = _surrounding_pixels(photo, box)
    if strength <= 0.0 or surroundings.size == 0 or not opaque.any():
        return character
    figure_tone = character[:, :, :3][opaque].astype(numpy.float32).mean(axis=0)
    shift = strength * (surroundings.mean(axis=0) - figure_tone)
    toned = character.copy()
    toned[:, :, :3] = numpy.clip(character[:, :, :3].astype(numpy.float32) + shift, 0, 255).astype(numpy.uint8)
    return toned


def _footprint(covered: numpy.ndarray) -> tuple[int, int, int] | None:
    rows, columns = numpy.nonzero(covered)
    if rows.size == 0:
        return None
    top, bottom = int(rows.min()), int(rows.max())
    band_start = bottom - max(1, int((bottom - top) * _FOOT_BAND_RATIO))
    standing_columns = columns[rows >= band_start]
    return int(standing_columns.min()), int(standing_columns.max()), bottom


def with_contact_shadow(photo: numpy.ndarray, covered: numpy.ndarray, darkness: float) -> numpy.ndarray:
    footprint = _footprint(covered)
    if darkness <= 0.0 or footprint is None:
        return photo
    left, right, ground = footprint
    half_width = max(2, (right - left) // 2)
    shadow = numpy.zeros(photo.shape[:2], dtype=numpy.float32)
    cv2.ellipse(
            shadow,
            ((left + right) // 2, ground),
            (int(half_width * _SHADOW_SPREAD), max(2, int(half_width * _SHADOW_FLATNESS))),
            0, 0, 360, 1.0, -1,
    )
    softness = _odd(max(3, half_width // 2))
    cast = numpy.where(covered, 0.0, cv2.GaussianBlur(shadow, (softness, softness), 0))
    darkened = photo.astype(numpy.float32) * (1.0 - darkness * cast[:, :, None])
    return numpy.clip(darkened, 0, 255).astype(numpy.uint8)
