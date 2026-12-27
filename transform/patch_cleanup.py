from __future__ import annotations

import cv2
import numpy

from transform.transform_config import CleanupConfig


def _outside_outlines(dark: numpy.ndarray, gap: int) -> numpy.ndarray:
    barrier = cv2.dilate(dark, None, iterations=gap)
    padded = numpy.pad(barrier, 1)
    cv2.floodFill(padded, None, (0, 0), 2)
    return padded[1:-1, 1:-1] == 2


def flat_within(grey: numpy.ndarray, window_pixels: int, max_deviation: float) -> numpy.ndarray:
    window = (window_pixels, window_pixels)
    variance = cv2.blur(grey * grey, window) - cv2.blur(grey, window) ** 2
    return variance < max_deviation ** 2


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
    candidates = eligible & flat_within(grey, config.window_pixels, config.max_deviation)
    near = cv2.dilate(dark, None, iterations=radius + radius // 2)
    regions = _open_regions(candidates, grey, spread, near, config)
    return _grown(regions, eligible, radius)


def _grown(regions: numpy.ndarray, eligible: numpy.ndarray, pixels: int) -> numpy.ndarray:
    expanded = regions.astype(numpy.uint8)
    for _ in range(pixels):
        expanded = cv2.dilate(expanded, None) & eligible
    return expanded.astype(bool)


def _with_soft_residue(patches: numpy.ndarray, grey: numpy.ndarray, eligible: numpy.ndarray,
                       config: CleanupConfig) -> numpy.ndarray:
    cores = cv2.erode(eligible.astype(numpy.uint8), None, iterations=config.window_pixels // 3)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cores)
    overlap = numpy.bincount(labels[patches], minlength=count)
    areas = stats[:, cv2.CC_STAT_AREA]
    sums = numpy.bincount(labels.ravel(), weights=grey.ravel(), minlength=count)
    means = sums / numpy.maximum(areas, 1)
    attached = (2 * overlap > areas) & (means > config.min_grey) & (means < config.light_grey)
    attached[0] = False
    return patches | attached[labels]


def _fill_weight(photo: numpy.ndarray, cleared: numpy.ndarray, painted: numpy.ndarray,
                 patches: numpy.ndarray, config: CleanupConfig) -> numpy.ndarray:
    grey = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    spread = numpy.ptp(photo, axis=2)
    outside = _outside_outlines((grey < config.outline_level // 2).astype(numpy.uint8), 0)
    available = painted & outside & (grey < config.rim_max_grey)
    residue = _with_soft_residue(patches, grey, available & (spread < config.max_channel_spread), config)
    distance = config.window_pixels + config.rim_pixels
    boundary = cv2.erode(painted.astype(numpy.uint8), None, iterations=distance) == 0
    boundary &= spread < numpy.ptp(cleared, axis=2)
    allowed = available & ((spread < config.max_channel_spread) | boundary)
    expanded = _grown(residue, allowed, config.rim_pixels)
    size = config.window_pixels // 2 | 1
    alpha = cv2.GaussianBlur(expanded.astype(numpy.float32), (size, size), 0)
    return alpha * allowed


def cleaned(photo: numpy.ndarray, cleared: numpy.ndarray, masks: numpy.ndarray, config: CleanupConfig,
            feather_pixels: int = 0) -> numpy.ndarray:
    changed = numpy.any(photo != cleared, axis=2)
    patches = flat_patches(photo, (masks > 0) & changed, config)
    if not patches.any():
        return photo
    footprint = cv2.dilate(masks.astype(numpy.uint8), None, iterations=feather_pixels // 2)
    alpha = _fill_weight(photo, cleared, changed & (footprint > 0), patches, config)
    fill = alpha > 0
    weight = alpha[fill, None]
    result = photo.copy()
    result[fill] = numpy.rint(photo[fill] * (1 - weight) + cleared[fill] * weight).astype(numpy.uint8)
    return result
