from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy

from sharedkernel.utils.geometry import BoundingBox

_SIZE_MULTIPLE = 16
_MINIMUM_SIDE = 256


def _odd(value: int) -> int:
    return value if value % 2 == 1 else value + 1


def _rounded_down(value: int) -> int:
    return max(_SIZE_MULTIPLE, value - value % _SIZE_MULTIPLE)


@dataclass(frozen=True)
class InpaintWindow:
    region: BoundingBox
    render_width: int
    render_height: int


def inpaint_window(person: BoundingBox, photo_shape: tuple[int, ...], context_ratio: float,
                   render_pixels: int, include: numpy.ndarray | None = None) -> InpaintWindow:
    photo_height, photo_width = photo_shape[:2]
    margin_x, margin_y = int(round(person.width * context_ratio)), int(round(person.height * context_ratio))
    region = BoundingBox(
            left=max(0, person.left - margin_x),
            top=max(0, person.top - margin_y),
            right=min(photo_width, person.right + margin_x),
            bottom=min(photo_height, person.bottom + margin_y),
    )
    if include is not None and include.any():
        x, y, width, height = cv2.boundingRect(include.astype(numpy.uint8))
        region = BoundingBox(min(region.left, x), min(region.top, y),
                             max(region.right, x + width), max(region.bottom, y + height))
    scale = render_pixels / max(region.width, region.height)
    width = max(_MINIMUM_SIDE, int(region.width * scale))
    height = max(_MINIMUM_SIDE, int(region.height * scale))
    return InpaintWindow(region=region, render_width=_rounded_down(width), render_height=_rounded_down(height))


def _cropped(image: numpy.ndarray, region: BoundingBox) -> numpy.ndarray:
    return image[region.top:region.bottom, region.left:region.right]


def window_image(image: numpy.ndarray, window: InpaintWindow) -> numpy.ndarray:
    return cv2.resize(_cropped(image, window.region), (window.render_width, window.render_height),
                      interpolation=cv2.INTER_LANCZOS4)


def window_mask(mask: numpy.ndarray, window: InpaintWindow) -> numpy.ndarray:
    return cv2.resize(_cropped(mask.astype(numpy.uint8), window.region), (window.render_width, window.render_height),
                      interpolation=cv2.INTER_NEAREST)


def pasted_back(canvas: numpy.ndarray, painted: numpy.ndarray, mask: numpy.ndarray, window: InpaintWindow,
                feather_pixels: int) -> numpy.ndarray:
    return blended_back(canvas, painted, window, paste_alpha(mask, window, feather_pixels))


def paste_alpha(mask: numpy.ndarray, window: InpaintWindow, feather_pixels: int,
                protected: numpy.ndarray | None = None) -> numpy.ndarray:
    region = window.region
    alpha = cv2.GaussianBlur(_cropped(mask, region).astype(numpy.float32),
                             (_odd(feather_pixels), _odd(feather_pixels)), 0)
    if protected is not None:
        alpha[_cropped(protected, region)] = 0
    return numpy.clip(alpha, 0.0, 1.0)


def blended_back(canvas: numpy.ndarray, painted: numpy.ndarray, window: InpaintWindow,
                 opacity: numpy.ndarray) -> numpy.ndarray:
    region = window.region
    restored = cv2.resize(painted, (region.width, region.height), interpolation=cv2.INTER_AREA)
    alpha = opacity[:, :, None]
    blended = _cropped(canvas, region).astype(numpy.float32) * (1.0 - alpha) + restored.astype(numpy.float32) * alpha
    composited = canvas.copy()
    composited[region.top:region.bottom, region.left:region.right] = numpy.clip(blended, 0, 255).astype(numpy.uint8)
    return composited


def grown_around(mask: numpy.ndarray, person: BoundingBox, growth_ratio: float) -> numpy.ndarray:
    radius = max(3, int(round(person.height * growth_ratio)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(radius), _odd(radius)))
    return cv2.dilate((mask > 0).astype(numpy.uint8), kernel)
