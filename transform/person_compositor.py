from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy

from sharedkernel.utils.geometry import BoundingBox

_ALPHA_CHANNEL = 3
_OPAQUE_THRESHOLD = 16


def largest_component_only(character: numpy.ndarray) -> numpy.ndarray:
    opaque = (character[:, :, _ALPHA_CHANNEL] > _OPAQUE_THRESHOLD).astype(numpy.uint8)
    component_count, labels, statistics, _ = cv2.connectedComponentsWithStats(opaque, connectivity=8)
    if component_count <= 2:
        return character
    largest_label = 1 + int(numpy.argmax(statistics[1:, cv2.CC_STAT_AREA]))
    kept = character.copy()
    kept[:, :, _ALPHA_CHANNEL] = numpy.where(labels == largest_label, character[:, :, _ALPHA_CHANNEL], 0)
    return kept


def crop_to_alpha(character: numpy.ndarray) -> numpy.ndarray:
    opaque_rows, opaque_columns = numpy.nonzero(character[:, :, _ALPHA_CHANNEL])
    if opaque_rows.size == 0:
        return character
    return character[opaque_rows.min():opaque_rows.max() + 1, opaque_columns.min():opaque_columns.max() + 1]


_MIN_TOUCH_RATIO = 0.02


def _ramp(length: int, band: int) -> numpy.ndarray:
    return numpy.clip((numpy.arange(length, dtype=numpy.float32) + 1.0) / max(1, band), 0.0, 1.0)


def with_faded_cuts(character: numpy.ndarray, fade_ratio: float, fade_bottom: bool) -> numpy.ndarray:
    height, width = character.shape[:2]
    opaque = character[:, :, _ALPHA_CHANNEL] > _OPAQUE_THRESHOLD
    fade = numpy.ones((height, width), dtype=numpy.float32)
    side_band = int(round(width * fade_ratio))
    if opaque[:, 0].sum() > _MIN_TOUCH_RATIO * height:
        fade *= _ramp(width, side_band)[None, :]
    if opaque[:, -1].sum() > _MIN_TOUCH_RATIO * height:
        fade *= _ramp(width, side_band)[::-1][None, :]
    if fade_bottom and opaque[-1].sum() > _MIN_TOUCH_RATIO * width:
        fade *= _ramp(height, int(round(height * fade_ratio)))[::-1][:, None]
    faded = character.copy()
    faded[:, :, _ALPHA_CHANNEL] = numpy.round(character[:, :, _ALPHA_CHANNEL] * fade).astype(numpy.uint8)
    return faded


def trimmed_character(character: numpy.ndarray) -> numpy.ndarray:
    return crop_to_alpha(largest_component_only(character))


def head_size(head: BoundingBox) -> float:
    return math.sqrt(max(0, head.width) * max(0, head.height))


@dataclass(frozen=True)
class HeadFit:
    person_head: BoundingBox
    character_head: BoundingBox
    allowance: float
    min_ratio: float

    def scale(self, height_scale: float) -> float:
        character_size = head_size(self.character_head)
        if character_size <= 0:
            return height_scale
        head_scale = self.allowance * head_size(self.person_head) / character_size
        return min(height_scale, max(self.min_ratio * height_scale, head_scale))

    def left(self, width: int, trimmed_width: int, photo_width: int) -> int:
        stretch = width / trimmed_width
        head_left, head_right = self.character_head.left * stretch, self.character_head.right * stretch
        person_centre = (self.person_head.left + self.person_head.right) / 2.0
        left = person_centre - (head_left + head_right) / 2.0
        lowest, highest = -head_left, photo_width - head_right
        if lowest <= highest:
            left = min(highest, max(lowest, left))
        return int(round(left))


@dataclass(frozen=True)
class PlacedCharacter:
    canvas: numpy.ndarray
    drawn_pixels: int
    drawn_height: int

    @property
    def covered(self) -> numpy.ndarray:
        return self.canvas[:, :, _ALPHA_CHANNEL] > _OPAQUE_THRESHOLD

    def visible_height(self, occluders: numpy.ndarray) -> float:
        rows = numpy.nonzero((self.covered & ~occluders).any(axis=1))[0]
        return float(rows.max() - rows.min() + 1) / self.drawn_height if rows.size and self.drawn_height else 0.0

    def visible_fraction(self, occluders: numpy.ndarray) -> float:
        return float((self.covered & ~occluders).sum()) / self.drawn_pixels if self.drawn_pixels else 0.0


def widened(width: int, box_width: int, max_stretch: float) -> int:
    return max(width, min(box_width, int(round(width * max_stretch))))


def placed_on_canvas(character: numpy.ndarray, box: BoundingBox, shape: tuple[int, int],
                     max_stretch: float = 1.0, fit: HeadFit | None = None) -> PlacedCharacter:
    trimmed = trimmed_character(character)
    height_scale = box.height / trimmed.shape[0]
    scale = fit.scale(height_scale) if fit is not None else height_scale
    height = max(1, int(round(trimmed.shape[0] * scale)))
    width = widened(max(1, int(round(trimmed.shape[1] * scale))), box.width, max_stretch)
    resized = cv2.resize(trimmed, (width, height), interpolation=cv2.INTER_AREA)
    drawn_pixels = int((resized[:, :, _ALPHA_CHANNEL] > _OPAQUE_THRESHOLD).sum())
    left = fit.left(width, trimmed.shape[1], shape[1]) if fit is not None else box.left + (box.width - width) // 2
    top = box.bottom - height
    canvas = numpy.zeros((shape[0], shape[1], 4), dtype=numpy.uint8)
    canvas_left, canvas_top = max(0, left), max(0, top)
    canvas_right, canvas_bottom = min(shape[1], left + width), min(shape[0], top + height)
    if canvas_right > canvas_left and canvas_bottom > canvas_top:
        canvas[canvas_top:canvas_bottom, canvas_left:canvas_right] = resized[
                canvas_top - top:canvas_bottom - top, canvas_left - left:canvas_right - left]
    return PlacedCharacter(canvas=canvas, drawn_pixels=drawn_pixels, drawn_height=height)


def within_silhouette(placed: PlacedCharacter, silhouette: numpy.ndarray, box: BoundingBox, margin_ratio: float,
                      free_top_ratio: float) -> PlacedCharacter:
    radius = max(3, int(round(box.height * margin_ratio)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    allowed = cv2.dilate(silhouette.astype(numpy.uint8), kernel) > 0
    allowed[:max(0, box.top + int(round(box.height * free_top_ratio)))] = True
    clipped = placed.canvas.copy()
    clipped[:, :, _ALPHA_CHANNEL] = numpy.where(allowed, placed.canvas[:, :, _ALPHA_CHANNEL], 0)
    return PlacedCharacter(canvas=largest_component_only(clipped), drawn_pixels=placed.drawn_pixels,
                           drawn_height=placed.drawn_height)


def behind(placed: PlacedCharacter, occluders: numpy.ndarray) -> PlacedCharacter:
    clipped = placed.canvas.copy()
    clipped[:, :, _ALPHA_CHANNEL] = numpy.where(occluders, 0, placed.canvas[:, :, _ALPHA_CHANNEL])
    return PlacedCharacter(canvas=largest_component_only(clipped), drawn_pixels=placed.drawn_pixels,
                           drawn_height=placed.drawn_height)


def pasted(photo: numpy.ndarray, placed: PlacedCharacter) -> numpy.ndarray:
    alpha = placed.canvas[:, :, _ALPHA_CHANNEL:].astype(numpy.float32) / 255.0
    blended = photo.astype(numpy.float32) * (1.0 - alpha) + placed.canvas[:, :, :3].astype(numpy.float32) * alpha
    return numpy.clip(blended, 0, 255).astype(numpy.uint8)


def paste_character(photo: numpy.ndarray, character: numpy.ndarray, box: BoundingBox, silhouette: numpy.ndarray,
                    margin_ratio: float, free_top_ratio: float = 0.0) -> tuple[numpy.ndarray, numpy.ndarray]:
    placed = within_silhouette(placed_on_canvas(character, box, photo.shape[:2]), silhouette, box, margin_ratio,
                               free_top_ratio)
    return pasted(photo, placed), placed.covered


def _odd(value: int) -> int:
    return value if value % 2 == 1 else value + 1


def toned_like(plate: numpy.ndarray, photo: numpy.ndarray, outside_people: numpy.ndarray) -> numpy.ndarray:
    if not outside_people.any():
        return plate
    shift = photo[outside_people].astype(numpy.float32).mean(axis=0) \
        - plate[outside_people].astype(numpy.float32).mean(axis=0)
    return numpy.clip(plate.astype(numpy.float32) + shift, 0, 255).astype(numpy.uint8)


def with_people_removed(photo: numpy.ndarray, plate: numpy.ndarray, people: numpy.ndarray,
                        feather_pixels: int) -> numpy.ndarray:
    outside_people = ~people.astype(bool)
    toned = toned_like(plate, photo, outside_people)
    alpha = cv2.GaussianBlur(people.astype(numpy.float32), (_odd(feather_pixels), _odd(feather_pixels)), 0)
    alpha = numpy.clip(alpha, 0.0, 1.0)[:, :, None]
    blended = photo.astype(numpy.float32) * (1.0 - alpha) + toned.astype(numpy.float32) * alpha
    return numpy.clip(blended, 0, 255).astype(numpy.uint8)
