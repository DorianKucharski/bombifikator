from __future__ import annotations

import cv2
import numpy

from transform.transform_config import CleanupConfig


def _outside_outlines(dark: numpy.ndarray, gap: int) -> numpy.ndarray:
    barrier = cv2.dilate(dark, None, iterations=gap)
    padded = numpy.pad(barrier, 1)
    cv2.floodFill(padded, None, (0, 0), 2)
    return padded[1:-1, 1:-1] == 2


def _flat(grey: numpy.ndarray, config: CleanupConfig) -> numpy.ndarray:
    window = (config.window_pixels, config.window_pixels)
    variance = cv2.blur(grey * grey, window) - cv2.blur(grey, window) ** 2
    return variance < config.max_deviation ** 2


def _outline_limit(brightness: float, spread: float, config: CleanupConfig) -> float:
    if spread <= config.neutral_spread:
        return config.max_neutral_outline
    if brightness >= config.light_grey:
        return config.max_light_outline
    return config.max_outline_fraction


def _open_regions(flat: numpy.ndarray, grey: numpy.ndarray, spread: numpy.ndarray, near: numpy.ndarray,
                  config: CleanupConfig) -> numpy.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(flat.astype(numpy.uint8))
    accepted = numpy.zeros(count, dtype=bool)
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        if area < config.min_area:
            continue
        box = numpy.s_[y:y + height, x:x + width]
        region = labels[box] == index
        brightness = float(grey[box][region].mean())
        if brightness < config.min_mean:
            continue
        border = region & (cv2.erode(region.astype(numpy.uint8), None, borderValue=0) == 0)
        limit = _outline_limit(brightness, float(spread[box][region].mean()), config)
        accepted[index] = near[box][border].mean() < limit
    return accepted[labels]


def flat_patches(photo: numpy.ndarray, painted: numpy.ndarray, config: CleanupConfig) -> numpy.ndarray:
    grey = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(numpy.float32)
    spread = numpy.ptp(photo, axis=2)
    dark = (grey < config.outline_level).astype(numpy.uint8)
    radius = config.window_pixels
    outside = _outside_outlines(dark, radius // 3)
    eligible = outside & (painted > 0) & (spread < config.max_channel_spread)
    eligible &= (grey >= config.min_grey) & (grey <= config.max_grey)
    candidates = eligible & _flat(grey, config)
    near = cv2.dilate(dark, None, iterations=radius + radius // 2)
    regions = _open_regions(candidates, grey, spread, near, config)
    expanded = regions.astype(numpy.uint8)
    for _ in range(radius):
        expanded = cv2.dilate(expanded, None) & eligible
    return expanded.astype(bool)


def cleaned(photo: numpy.ndarray, cleared: numpy.ndarray, masks: numpy.ndarray, config: CleanupConfig) -> numpy.ndarray:
    painted = (masks > 0) & numpy.any(photo != cleared, axis=2)
    patches = flat_patches(photo, painted, config)
    if not patches.any():
        return photo
    alpha = cv2.GaussianBlur(patches.astype(numpy.float32), (config.window_pixels, config.window_pixels), 0)
    weight = alpha[patches, None]
    result = photo.copy()
    result[patches] = numpy.rint(photo[patches] * (1 - weight) + cleared[patches] * weight).astype(numpy.uint8)
    return result
