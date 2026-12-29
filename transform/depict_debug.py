from __future__ import annotations

from itertools import combinations
from pathlib import Path

import cv2
import numpy
import tomli_w

from sharedkernel.utils.geometry import BoundingBox
from sharedkernel.utils.paths import ensure_directory
from transform.depth_painting import MatteSelection
from transform.latent_lock import LatentLock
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


def write_order(output_dir: Path, stem: str, order: str, masks: dict[int, numpy.ndarray]) -> None:
    directory = ensure_directory(output_dir / "depict_debug" / stem)
    pairs = [[first, second] for first, second in combinations(masks, 2) if (masks[first] & masks[second]).any()]
    with (directory / "order.toml").open("wb") as handle:
        tomli_w.dump({"paint_order": order, "people": list(masks), "overlap_pairs": pairs}, handle)


def write_protection(output_dir: Path, task: PaintingTask, rank: int, head: BoundingBox,
                     original: numpy.ndarray, effective: numpy.ndarray, protected: numpy.ndarray,
                     locks: tuple[LatentLock, ...] = (), alpha: numpy.ndarray | None = None,
                     selection: MatteSelection | None = None, changed: int = 0) -> None:
    directory = ensure_directory(output_dir / "depict_debug" / task.photo_stem)
    prefix = f"r{rank:02d}_p{task.person_index}"
    region = numpy.s_[head.top:head.bottom, head.left:head.right]
    images = {"original": original, "effective": effective, "protected": protected}
    metrics = {
        "mask_before": int(original.sum()),
        "mask_after": int(effective.sum()),
        "head_before": int(original[region].sum()),
        "head_after": int(effective[region].sum()),
        "head_estimated": task.head is None,
        "skipped_empty": selection is None,
        "changed_protected_pixels": changed,
        "mixed_patches": [int(lock.mixed.sum()) for lock in locks],
    }
    if selection is not None:
        metrics.update(matte_coverage=selection.coverage, fallback=selection.fallback)
    if alpha is not None:
        numpy.save(directory / f"{prefix}_alpha.npy", alpha)
    for index, lock in enumerate(locks):
        images[f"lock{index}"] = lock.locked
        images[f"mixed{index}"] = lock.mixed
    for name, image in images.items():
        path = directory / f"{prefix}_{name}.png"
        if not cv2.imwrite(str(path), image.astype(numpy.uint8) * 255):
            raise OSError(f"Could not write {path}")
    with (directory / f"{prefix}_protection.toml").open("wb") as handle:
        tomli_w.dump(metrics, handle)
