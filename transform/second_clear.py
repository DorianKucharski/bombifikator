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


def flat_grey_residue(cleared: numpy.ndarray, area: numpy.ndarray, config: DepthPaintingConfig) -> numpy.ndarray:
    inside = area > 0
    grey = cv2.cvtColor(cleared, cv2.COLOR_BGR2GRAY).astype(numpy.float32)
    greyish = numpy.ptp(cleared, axis=2) < config.residue_max_channel_spread
    in_range = (grey >= config.residue_min_grey) & (grey <= config.residue_max_grey)
    flat = flat_within(grey, config.residue_window_pixels, config.residue_max_deviation)
    candidates = (inside & greyish & in_range & flat).astype(numpy.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidates)
    large = stats[:, cv2.CC_STAT_AREA] >= config.residue_min_area
    large[0] = False
    residue = large[labels].astype(numpy.uint8)
    grown = cv2.dilate(residue, None, iterations=config.residue_grow_pixels)
    return (grown > 0) & inside


def cleared_again(inpainter: "LamaInpainter", cleared: numpy.ndarray, residue: numpy.ndarray,
                  rendering: RenderingConfig) -> numpy.ndarray:
    if not residue.any():
        return cleared
    hole = residue.astype(numpy.uint8)
    return with_people_removed(cleared, render_plate(inpainter, cleared, hole, rendering), hole,
                               rendering.plate_feather_pixels)
