from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy

from transform.background_plate import render_plate
from transform.patch_cleanup import flat_within
from transform.person_compositor import with_people_removed
from transform.transform_config import DepthPaintingConfig, RenderingConfig

if TYPE_CHECKING:
    from transform.lama_inpainter import LamaInpainter


def _surrounding_brightness(grey: numpy.ndarray, outside: numpy.ndarray,
                            config: DepthPaintingConfig) -> tuple[numpy.ndarray, numpy.ndarray]:
    scale = config.residue_context_pixels / max(grey.shape)
    size = (max(1, round(grey.shape[1] * scale)), max(1, round(grey.shape[0] * scale)))
    small_grey = cv2.resize(grey, size, interpolation=cv2.INTER_AREA)
    small_outside = cv2.resize(outside.astype(numpy.float32), size, interpolation=cv2.INTER_AREA)
    sigma = config.residue_context_sigma_ratio * config.residue_context_pixels
    weighted = cv2.GaussianBlur(small_grey * small_outside, (0, 0), sigma)
    support = cv2.GaussianBlur(small_outside, (0, 0), sigma)
    brightness = weighted / numpy.maximum(support, 1e-6)
    full_size = (grey.shape[1], grey.shape[0])
    return (cv2.resize(brightness, full_size, interpolation=cv2.INTER_LINEAR),
            cv2.resize(support, full_size, interpolation=cv2.INTER_LINEAR))


def _anchored_regions(candidates: numpy.ndarray, anchors: numpy.ndarray, min_area: int) -> numpy.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidates.astype(numpy.uint8))
    kept = numpy.zeros(count, dtype=bool)
    kept[labels[anchors]] = True
    kept &= stats[:, cv2.CC_STAT_AREA] >= min_area
    kept[0] = False
    return kept[labels]


def flat_grey_residue(cleared: numpy.ndarray, area: numpy.ndarray, config: DepthPaintingConfig) -> numpy.ndarray:
    inside = area > 0
    grey = cv2.cvtColor(cleared, cv2.COLOR_BGR2GRAY).astype(numpy.float32)
    surrounding, support = _surrounding_brightness(grey, ~inside, config)
    darker_than_surroundings = surrounding - grey > config.residue_min_darkening
    greyish = numpy.ptp(cleared, axis=2) < config.residue_max_channel_spread
    flat = flat_within(grey, config.residue_window_pixels, config.residue_max_deviation)
    candidates = inside & greyish & flat & darker_than_surroundings
    near_the_photo = candidates & (support > config.residue_min_support)
    residue = _anchored_regions(candidates, near_the_photo, config.residue_min_area)
    grown = cv2.dilate(residue.astype(numpy.uint8), None, iterations=config.residue_grow_pixels)
    return (grown > 0) & inside


def worth_clearing_again(residue: numpy.ndarray, area: numpy.ndarray, config: DepthPaintingConfig) -> bool:
    covered = int(residue.sum())
    return 0 < covered <= config.residue_max_fraction * int((area > 0).sum())


def cleared_again(inpainter: "LamaInpainter", cleared: numpy.ndarray, residue: numpy.ndarray,
                  rendering: RenderingConfig) -> numpy.ndarray:
    if not residue.any():
        return cleared
    hole = residue.astype(numpy.uint8)
    return with_people_removed(cleared, render_plate(inpainter, cleared, hole, rendering), hole,
                               rendering.plate_feather_pixels)
