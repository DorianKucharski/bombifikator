from __future__ import annotations

from pathlib import Path

import cv2
import numpy
import tomli_w

from sharedkernel.utils.paths import ensure_directory
from transform.painting_plan import PaintingTask
from transform.scene_inpainting import InpaintWindow


def write_depict_debug(output_dir: Path, task: PaintingTask, rank: int, window: InpaintWindow,
                       painted: numpy.ndarray, matte: numpy.ndarray, mask: numpy.ndarray, kept: numpy.ndarray) -> None:
    directory = ensure_directory(output_dir / "depict_debug" / task.photo_stem)
    prefix = f"r{rank:02d}_p{task.person_index}"
    images = {
        "window": painted,
        "matte": matte,
        "mask": (mask > 0).astype(numpy.uint8) * 255,
        "kept": kept.astype(numpy.uint8) * 255,
    }
    for name, image in images.items():
        path = directory / f"{prefix}_{name}.png"
        if not cv2.imwrite(str(path), image):
            raise OSError(f"Could not write {path}")
    region = window.region
    geometry = {
        "left": region.left,
        "top": region.top,
        "width": region.width,
        "height": region.height,
        "render_width": window.render_width,
        "render_height": window.render_height,
    }
    with (directory / f"{prefix}.toml").open("wb") as handle:
        tomli_w.dump(geometry, handle)
