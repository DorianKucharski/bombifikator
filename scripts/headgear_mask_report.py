from __future__ import annotations

import argparse
import csv
import re
import sys
import tomllib
from dataclasses import replace
from pathlib import Path

import cv2
import numpy

from sharedkernel.config_provider import ConfigProvider
from sharedkernel.utils.geometry import BoundingBox
from transform.depth_painting import found_head, matte_selection, with_headgear
from transform.painting_plan import PaintingTask, read_plan
from transform.scene_inpainting import InpaintWindow
from transform.transform_config import DepthPaintingConfig


_Row = tuple[str, int, str, int, float, int, float, int, int, float]


def _gray(path: Path) -> numpy.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read {path}")
    return image


def _foreground(prefix: Path, mask: numpy.ndarray) -> numpy.ndarray:
    matte = prefix.parent / f"{prefix.name}_matte.png"
    if not matte.exists():
        return _gray(prefix.parent / f"{prefix.name}_kept.png") > 0
    geometry = tomllib.loads(prefix.with_suffix(".toml").read_text())
    x, y = geometry["left"], geometry["top"]
    region = BoundingBox(x, y, x + geometry["width"], y + geometry["height"])
    window = InpaintWindow(region, geometry["render_width"], geometry["render_height"])
    return matte_selection(mask, _gray(matte), window, 0).foreground


def _interior(mask: numpy.ndarray) -> numpy.ndarray:
    return cv2.erode(mask.astype(numpy.uint8), None) > 0


def edge_counts(old: numpy.ndarray, new: numpy.ndarray, foreground: numpy.ndarray) -> tuple[int, int]:
    contacts = foreground & old & ~_interior(old)
    return int(contacts.sum()), int((contacts & _interior(new)).sum())


def _measure(prefix: Path, task: PaintingTask, nearer: numpy.ndarray,
             config: DepthPaintingConfig) -> tuple[int, float, int, float, int, int, float]:
    old = _gray(prefix.parent / f"{prefix.name}_mask.png") > 0
    protected = prefix.parent / f"{prefix.name}_protected.png"
    blocked = nearer | (_gray(protected) > 0) if protected.exists() else nearer
    head = found_head(task.box, task.head, config)
    new = with_headgear(old, head, config, task.slug, blocked)
    contacts, inside = edge_counts(old, new, _foreground(prefix, old))
    return (int(old.sum()), round(100 * old.mean(), 3), int(new.sum()), round(100 * new.mean(), 3),
            contacts, inside, round(100 * inside / max(1, contacts), 3))


def _photo_rows(photo: Path, tasks: dict[int, PaintingTask], config: DepthPaintingConfig) -> list[_Row]:
    order = photo / "order.toml"
    indices = [int(path.stem.split("_")[1][1:]) for path in sorted(photo.glob("r*_p*_mask.png"))]
    nearest_first = False
    if order.exists():
        metadata = tomllib.loads(order.read_text())
        indices = metadata["people"]
        nearest_first = metadata["paint_order"] == "nearest_first"
    ranked = list(enumerate(indices))
    if not nearest_first:
        ranked.reverse()
    rows: list[_Row] = []
    nearer = None
    for rank, index in ranked:
        silhouette = _gray(photo.parents[1] / "masks" / f"{photo.name}_person{index}.png") > 0
        if nearer is None:
            nearer = numpy.zeros_like(silhouette)
        prefix = photo / f"r{rank:02d}_p{index}"
        if (photo / f"{prefix.name}_mask.png").exists():
            task = tasks[index]
            rows.append((photo.name, index, task.slug, *_measure(prefix, task, nearer, config)))
        nearer |= silhouette
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", nargs="?", type=Path, default=Path("data/output"))
    root = parser.parse_args().output
    provider = ConfigProvider.from_file(Path("config/config.toml"))
    config = replace(DepthPaintingConfig.from_config_provider(provider), character_headgear_mask=True)
    writer = csv.writer(sys.stdout)
    writer.writerow(("run", "seed", "photo", "person", "character", "old_px", "old_pct", "new_px", "new_pct",
                     "contacts", "inside", "inside_pct"))
    for debug in sorted(root.rglob("depict_debug")):
        run = debug.parent
        seed = re.search(r"(?:^|_)s(\d+)$", run.name)
        plan = read_plan(run / "plan.toml")
        for photo in sorted(path for path in debug.iterdir() if path.is_dir()):
            tasks = {task.person_index: task for task in plan if task.photo_stem == photo.name}
            writer.writerows((run.relative_to(root), seed[1] if seed else "unknown", *row)
                             for row in _photo_rows(photo, tasks, config))


if __name__ == "__main__":
    main()
