from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy

from sharedkernel.config_provider import ConfigProvider
from sharedkernel.utils.geometry import BoundingBox
from transform.latent_lock import editable_patches
from transform.scene_inpainting import InpaintWindow, window_mask


@dataclass(frozen=True)
class Thresholds:
    window: int
    difference: float
    min_gray: float
    max_spread: float
    max_std: float
    fill_split: float
    size_split: float

    @classmethod
    def from_config_provider(cls, provider: ConfigProvider) -> Thresholds:
        return cls(provider.get_int("window"), provider.get_float("difference"), provider.get_float("min_gray"),
                   provider.get_float("max_spread"), provider.get_float("max_std"), provider.get_float("fill_split"),
                   provider.get_float("size_split"))


@dataclass(frozen=True)
class Counts:
    pixels: int
    survived: int
    flat: int

    def rates(self) -> dict[str, int | float]:
        if not self.pixels:
            return {"pixels": 0}
        return {"pixels": self.pixels, "survival_pct": round(100 * self.survived / self.pixels, 3),
                "flat_pct": round(100 * self.flat / self.pixels, 3)}


@dataclass(frozen=True)
class Residue:
    surviving: numpy.ndarray
    flat: numpy.ndarray

    def within(self, zone: numpy.ndarray) -> Counts:
        return Counts(int(zone.sum()), int((zone & self.surviving).sum()), int((zone & self.flat).sum()))


def residue(original: numpy.ndarray, result: numpy.ndarray, limits: Thresholds) -> Residue:
    if original.shape != result.shape:
        raise ValueError(f"Result shape {result.shape} differs from original {original.shape}")
    kernel = (limits.window, limits.window)
    difference = cv2.absdiff(original, result).mean(axis=2, dtype=numpy.float32)
    surviving = cv2.blur(difference, kernel) < limits.difference
    gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY).astype(numpy.float32)
    variance = cv2.blur(gray ** 2, kernel) - cv2.blur(gray, kernel) ** 2
    neutral = (gray >= limits.min_gray) & (numpy.ptp(result, axis=2) <= limits.max_spread)
    return Residue(surviving, neutral & (variance <= limits.max_std ** 2))


def _grid_zones(area: numpy.ndarray, window: InpaintWindow) -> dict[str, numpy.ndarray]:
    rendered = window_mask(area, window) > 0
    editable = editable_patches(rendered)
    mixed = editable & editable_patches(~rendered)
    region = window.region
    zones = {}
    for name, cells in (("mixed", mixed), ("full", editable & ~mixed)):
        projected = numpy.zeros_like(area, dtype=bool)
        projected[region.top:region.bottom, region.left:region.right] = cv2.resize(
                cells.astype(numpy.uint8), (region.width, region.height), interpolation=cv2.INTER_NEAREST_EXACT)
        zones[name] = projected & area
    return zones


def zones(mask: numpy.ndarray, area: numpy.ndarray, head: BoundingBox, window: InpaintWindow,
          edge_width: int) -> dict[str, numpy.ndarray]:
    face = numpy.zeros_like(mask, dtype=bool)
    face[head.top:head.bottom, head.left:head.right] = True
    core = cv2.erode(mask.astype(numpy.uint8), None, iterations=edge_width) > 0
    grid = _grid_zones(area, window)
    return {"paint": mask, "grown": area, "head": mask & face, "body": mask & ~face, "ring": area & ~mask,
            "edge": mask & ~core, "core": core, **grid,
            "paint_mixed": mask & grid["mixed"], "paint_full": mask & grid["full"],
            "unmapped": area & ~(grid["mixed"] | grid["full"])}
