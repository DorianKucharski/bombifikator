from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy

from transform.scene_inpainting import InpaintWindow

_NEUTRAL_GRAY = (128, 128, 128)


@dataclass(frozen=True)
class CloseUpZoom:
    window: InpaintWindow
    scale: float

    @classmethod
    def for_head(cls, window: InpaintWindow, head_height: int, target_ratio: float) -> CloseUpZoom:
        scale = target_ratio * window.region.height / max(1, head_height)
        return cls(window, min(1.0, scale))

    @property
    def _size(self) -> tuple[int, int]:
        return self.window.render_width, self.window.render_height

    def _from_photo(self) -> numpy.ndarray:
        region = self.window.region
        width, height = self._size
        x_scale = self.scale * width / region.width
        y_scale = self.scale * height / region.height
        x_center = (region.left + region.right - 1) / 2
        y_center = (region.top + region.bottom - 1) / 2
        return numpy.array([[x_scale, 0, (width - 1) / 2 - x_center * x_scale],
                            [0, y_scale, (height - 1) / 2 - y_center * y_scale]])

    def _from_window(self) -> numpy.ndarray:
        width, height = self._size
        return cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), 0, self.scale)

    def scene(self, canvas: numpy.ndarray) -> numpy.ndarray:
        return cv2.warpAffine(canvas, self._from_photo(), self._size, borderValue=_NEUTRAL_GRAY)

    def mask(self, mask: numpy.ndarray) -> numpy.ndarray:
        return cv2.warpAffine(mask.astype(numpy.uint8), self._from_photo(), self._size, flags=cv2.INTER_NEAREST)

    def control(self, control: numpy.ndarray) -> numpy.ndarray:
        return cv2.warpAffine(control, self._from_window(), self._size)

    def enlarged(self, painted: numpy.ndarray) -> numpy.ndarray:
        return cv2.warpAffine(painted, self._from_window(), self._size, flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC)
