from __future__ import annotations

import cv2
import numpy

from sharedkernel.utils.geometry import BoundingBox


def person_disparity(disparity: numpy.ndarray, silhouette: numpy.ndarray, percentile: float) -> float:
    return float(numpy.percentile(disparity[silhouette], percentile)) if silhouette.any() else 0.0


def nearer_than_person(disparity: numpy.ndarray, silhouette: numpy.ndarray, replaced: numpy.ndarray,
                       box: BoundingBox, percentile: float, margin: float, opening_ratio: float) -> numpy.ndarray:
    level = person_disparity(disparity, silhouette, percentile)
    nearer = (disparity > level * (1.0 + margin)) & ~replaced
    radius = max(1, int(round(box.height * opening_ratio)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.morphologyEx(nearer.astype(numpy.uint8), cv2.MORPH_OPEN, kernel) > 0
