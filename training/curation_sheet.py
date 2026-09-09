from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy

_BACKGROUND_VALUE = 24
_LABEL_HEIGHT = 22
_LABEL_COLOUR = (255, 255, 255)


def grid_width_for(image_count: int) -> int:
    return max(1, math.ceil(math.sqrt(image_count)))


def _labelled_tile(image: numpy.ndarray, label: str, tile_pixels: int) -> numpy.ndarray:
    scale = tile_pixels / max(image.shape[0], image.shape[1])
    resized = cv2.resize(image, (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))))
    tile = numpy.full((tile_pixels + _LABEL_HEIGHT, tile_pixels, 3), _BACKGROUND_VALUE, dtype=numpy.uint8)
    top = (tile_pixels - resized.shape[0]) // 2
    left = (tile_pixels - resized.shape[1]) // 2
    tile[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    cv2.putText(tile, label, (4, tile_pixels + _LABEL_HEIGHT - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                _LABEL_COLOUR, 1, cv2.LINE_AA)
    return tile


def build_curation_sheet(images: dict[str, numpy.ndarray], tile_pixels: int) -> numpy.ndarray:
    grid_width = grid_width_for(len(images))
    tiles = [_labelled_tile(image, label, tile_pixels) for label, image in images.items()]
    blank = numpy.full(tiles[0].shape, _BACKGROUND_VALUE, dtype=numpy.uint8)
    padded = tiles + [blank] * (grid_width * math.ceil(len(tiles) / grid_width) - len(tiles))
    rows = [numpy.hstack(padded[start:start + grid_width]) for start in range(0, len(padded), grid_width)]
    return numpy.vstack(rows)


def write_curation_sheet(dataset_dir: Path, sheet_path: Path, tile_pixels: int) -> int:
    images = {path.stem: cv2.imread(str(path)) for path in sorted(dataset_dir.glob("*.png"))}
    readable = {label: image for label, image in images.items() if image is not None}
    if not readable:
        return 0
    cv2.imwrite(str(sheet_path), build_curation_sheet(readable, tile_pixels))
    return len(readable)
