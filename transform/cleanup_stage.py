from __future__ import annotations

from pathlib import Path

import cv2
import numpy

from transform.depth_painting import found_head, paint_mask
from transform.painting_plan import PaintingTask, read_plan
from transform.patch_cleanup import cleaned
from transform.transform_config import CleanupConfig, DepthPaintingConfig


def _read(path: Path, mode: int, shape: tuple[int, ...]) -> numpy.ndarray:
    image = cv2.imread(str(path), mode)
    if image is None or image.shape != shape:
        raise ValueError(f"missing or incompatible image: {path}")
    return image


def _painted_area(directory: Path, stem: str, shape: tuple[int, ...], tasks: tuple[PaintingTask, ...],
                  depth: DepthPaintingConfig) -> numpy.ndarray:
    planned = {task.person_index: task for task in tasks}
    prefix = f"{stem}_person"
    paths = {int(path.stem[len(prefix):]): path for path in directory.glob("*.png")
             if path.stem.startswith(prefix) and path.stem[len(prefix):].isdecimal()}
    if not paths or planned.keys() - paths.keys():
        raise ValueError(f"missing person masks for {stem}")
    union = numpy.zeros(shape, dtype=bool)
    for index in planned or paths:
        mask = _read(paths[index], cv2.IMREAD_GRAYSCALE, shape)
        if index in planned:
            task = planned[index]
            mask = paint_mask(mask, task.box, found_head(task.box, task.head, depth), depth, task.slug)
        union |= mask > 0
    return union


def cleanup_stage(source: Path, output: Path, depth: DepthPaintingConfig, config: CleanupConfig) -> int:
    photos = sorted((source / "depicted").glob("*.png"))
    if not photos:
        raise ValueError(f"no depicted photos in {source}")
    plan = source / "plan.toml"
    tasks = read_plan(plan) if plan.is_file() else ()
    output.mkdir(parents=True, exist_ok=False)
    destination = output / "depicted"
    destination.mkdir()
    for path in photos:
        photo = cv2.imread(str(path))
        if photo is None:
            raise ValueError(f"unreadable photo: {path}")
        cleared = _read(source / "cleared" / path.name, cv2.IMREAD_COLOR, photo.shape)
        planned = tuple(task for task in tasks if task.photo_stem == path.stem)
        masks = _painted_area(source / "masks", path.stem, photo.shape[:2], planned, depth)
        result = cleaned(photo, cleared, masks, config, depth.feather_pixels if planned else 0)
        if not cv2.imwrite(str(destination / path.name), result):
            raise OSError(f"cannot save cleaned photo: {path.name}")
    return len(photos)
