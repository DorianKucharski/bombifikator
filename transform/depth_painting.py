from __future__ import annotations

import functools
from dataclasses import dataclass

import cv2
import numpy

from sharedkernel.utils.geometry import BoundingBox
from transform.scene_inpainting import InpaintWindow, grown_around, window_image
from transform.transform_config import DepthPaintingConfig, Headgear

DEPTH_NEGATIVE_PROMPT = ("photorealistic skin, human face, real person, white background, blank background, "
                         "blurry, deformed, extra limbs, several characters, watermark, text")
_LOW_PERCENTILE = 1.0
_HIGH_PERCENTILE = 99.0
_HEAD_FEATHER_DIVISOR = 2
_MATTE_THRESHOLD = 127


def lifted(mask: numpy.ndarray, rows: int) -> numpy.ndarray:
    if rows <= 0:
        return mask.copy()
    shifted = numpy.zeros_like(mask)
    shifted[:mask.shape[0] - rows] = mask[rows:]
    return shifted


def paint_mask(silhouette: numpy.ndarray, person: BoundingBox, head: BoundingBox,
               config: DepthPaintingConfig, slug: str = "", nearer: numpy.ndarray | None = None) -> numpy.ndarray:
    mask = _base_mask(silhouette, person, head, config)
    return with_headgear(mask, head, config, slug, nearer)


def with_headgear(mask: numpy.ndarray, head: BoundingBox, config: DepthPaintingConfig,
                  slug: str, nearer: numpy.ndarray | None) -> numpy.ndarray:
    gear = config.headgear_for(slug)
    if gear is None:
        return mask
    extra = _headgear_mask(head, gear, mask.shape)
    if nearer is not None:
        extra &= ~nearer
    return mask | extra


def _headgear_mask(head: BoundingBox, gear: Headgear, shape: tuple[int, ...]) -> numpy.ndarray:
    rows, columns = numpy.ogrid[:shape[0], :shape[1]]
    radius_x = max(0.5, head.width * gear.width_ratio / 2)
    radius_y = max(0.5, head.height * gear.height_ratio / 2)
    across = (columns + 0.5 - (head.left + head.right) / 2) / radius_x
    down = (rows + 0.5 - head.bottom + radius_y) / radius_y
    return across ** 2 + down ** 2 <= 1.0


def _base_mask(silhouette: numpy.ndarray, person: BoundingBox, head: BoundingBox,
               config: DepthPaintingConfig) -> numpy.ndarray:
    grown = grown_around(silhouette, person, config.mask_growth_ratio)
    rise = int(person.height * config.headroom_ratio)
    headroom = numpy.zeros_like(grown)
    if config.head_area_mask:
        area = head_area(head, rise, grown.shape, config)
        headroom[area.top:area.bottom, area.left:area.right] = 1
        return numpy.maximum(grown, headroom)
    raised = lifted(grown, rise)
    if config.rounded_headroom:
        return numpy.maximum(grown, raised * head_dome(head, rise, grown.shape))
    headroom[:, head.left:head.right] = raised[:, head.left:head.right]
    return numpy.maximum(grown, headroom)


def head_dome(head: BoundingBox, rise: int, shape: tuple[int, ...]) -> numpy.ndarray:
    rows, columns = numpy.ogrid[:shape[0], :shape[1]]
    half_width = max(head.width / 2, 1.0)
    below = max(head.height / 2, half_width)
    reach = numpy.where(rows < head.top, rise + below, below)
    across = (columns + 0.5 - (head.left + head.right) / 2) / half_width
    down = (rows + 0.5 - head.top) / reach
    return (across ** 2 + down ** 2 <= 1.0).astype(numpy.uint8)


def head_area(head: BoundingBox, rise: int, shape: tuple[int, ...], config: DepthPaintingConfig) -> BoundingBox:
    side = int(head.width * config.head_side_ratio)
    return BoundingBox(left=max(0, head.left - side), top=max(0, head.top - rise),
                       right=min(shape[1], head.right + side), bottom=min(shape[0], head.bottom))


def _covered_by(shape: tuple[int, ...], silhouettes: tuple[numpy.ndarray, ...]) -> numpy.ndarray:
    return functools.reduce(numpy.logical_or, (silhouette > 0 for silhouette in silhouettes),
                            numpy.zeros(shape, dtype=bool))


def owned_by_nearer(silhouettes_farthest_first: tuple[numpy.ndarray, ...]) -> tuple[numpy.ndarray, ...]:
    return tuple((silhouette > 0) & ~_covered_by(silhouette.shape, silhouettes_farthest_first[rank + 1:])
                 for rank, silhouette in enumerate(silhouettes_farthest_first))


def found_head(person: BoundingBox, head: BoundingBox | None, config: DepthPaintingConfig) -> BoundingBox:
    if head is not None:
        return head
    return BoundingBox(left=person.left, top=person.top, right=person.right,
                       bottom=person.top + int(person.height * config.missing_head_ratio))


def head_region(person: BoundingBox, head: BoundingBox | None, shape: tuple[int, ...],
                config: DepthPaintingConfig) -> BoundingBox:
    found = found_head(person, head, config)
    side, rise = int(found.width * config.head_side_ratio), int(found.height * config.head_rise_ratio)
    return BoundingBox(left=max(0, found.left - side), top=max(0, found.top - rise),
                       right=min(shape[1], found.right + side), bottom=min(shape[0], found.bottom))


def softened_within(disparity: numpy.ndarray, region: BoundingBox) -> numpy.ndarray:
    size = max(region.width, region.height) | 1
    blurred = cv2.GaussianBlur(disparity, (size, size), 0)
    weight = numpy.zeros(disparity.shape, dtype=numpy.float32)
    weight[region.top:region.bottom, region.left:region.right] = 1.0
    feather = (size // _HEAD_FEATHER_DIVISOR) | 1
    weight = cv2.GaussianBlur(weight, (feather, feather), 0)
    return disparity * (1.0 - weight) + blurred * weight


def matted(mask: numpy.ndarray, matte: numpy.ndarray, window: InpaintWindow, min_coverage: float) -> numpy.ndarray:
    return matte_selection(mask, matte, window, min_coverage).kept


@dataclass(frozen=True)
class MatteSelection:
    kept: numpy.ndarray
    foreground: numpy.ndarray
    coverage: float
    fallback: bool


def matte_selection(mask: numpy.ndarray, matte: numpy.ndarray, window: InpaintWindow,
                    min_coverage: float) -> MatteSelection:
    region = window.region
    painted = mask > 0
    placed = numpy.zeros_like(painted)
    placed[region.top:region.bottom, region.left:region.right] = cv2.resize(
            matte, (region.width, region.height), interpolation=cv2.INTER_LINEAR) > _MATTE_THRESHOLD
    kept = painted & placed
    within = painted[region.top:region.bottom, region.left:region.right].sum()
    accepted = int(kept.sum())
    fallback = bool(accepted < min_coverage * within)
    return MatteSelection(painted if fallback else kept, kept, accepted / max(1, int(within)), fallback)


def control_image(disparity: numpy.ndarray, window: InpaintWindow) -> numpy.ndarray:
    region = window.region
    cropped = disparity[region.top:region.bottom, region.left:region.right].astype(numpy.float32)
    low, high = numpy.percentile(cropped, _LOW_PERCENTILE), numpy.percentile(cropped, _HIGH_PERCENTILE)
    scaled = numpy.clip((disparity.astype(numpy.float32) - low) / max(high - low, 1e-6), 0.0, 1.0)
    gray = window_image((scaled * 255).astype(numpy.uint8), window)
    return numpy.stack([gray] * 3, axis=-1)
