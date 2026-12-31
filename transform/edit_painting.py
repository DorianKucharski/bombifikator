from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy

from transform.head_locator import on_white
from transform.painting_plan import PaintingTask
from transform.patch_cleanup import cleaned
from transform.scene_inpainting import (InpaintWindow, blended_back, grown_around, inpaint_window, paste_alpha,
                                         window_image, window_mask)
from transform.transform_config import CleanupConfig, EditPaintingConfig, TrainedCharacter

_MATTE_THRESHOLD = 127
_MANIFEST_FILE_NAME = "manifest.toml"
_OPAQUE = 4


@dataclass(frozen=True)
class EditRequest:
    scene: numpy.ndarray
    area: numpy.ndarray
    references: tuple[numpy.ndarray, ...]
    instruction: str
    seed: int


class EditPainter(Protocol):
    def use(self, slug: str) -> None: ...

    def paint(self, request: EditRequest) -> numpy.ndarray: ...


class Matting(Protocol):
    def cut_out(self, image: numpy.ndarray) -> numpy.ndarray: ...


@dataclass(frozen=True)
class EditedPhoto:
    canvas: numpy.ndarray
    painted_area: numpy.ndarray


def _first_card(character_dir: Path) -> Path | None:
    manifest = character_dir / _MANIFEST_FILE_NAME
    if manifest.is_file():
        with manifest.open("rb") as handle:
            listed = [character_dir / entry["file_name"] for entry in tomllib.load(handle).get("references", [])]
        return next((path for path in listed if path.is_file()), None)
    return next(iter(sorted(character_dir.glob("*.png"))), None)


def reference_path(slug: str, config: EditPaintingConfig) -> Path:
    chosen = config.references.get(slug)
    if chosen is not None:
        if not chosen.is_file():
            raise ValueError(f"reference for '{slug}' not found: {chosen}")
        return chosen
    card = _first_card(config.references_dir / slug)
    if card is None:
        raise ValueError(f"no reference for '{slug}': add it to transform.edit_painting.references "
                         f"or build cards in {config.references_dir / slug}")
    return card


def reference_image(path: Path) -> numpy.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"unreadable reference: {path}")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return on_white(image) if image.shape[2] == _OPAQUE else image


def edit_instruction(config: EditPaintingConfig, character: TrainedCharacter) -> str:
    subject = character.subject if config.use_character_loras else character.appearance
    return config.instruction.format(subject=subject)


def edit_area(mask: numpy.ndarray, task: PaintingTask, config: EditPaintingConfig) -> numpy.ndarray:
    return grown_around(mask, task.box, config.area_growth_ratio)


def placed_matte(matte: numpy.ndarray, window: InpaintWindow, shape: tuple[int, ...]) -> numpy.ndarray:
    region = window.region
    placed = numpy.zeros(shape[:2], dtype=bool)
    placed[region.top:region.bottom, region.left:region.right] = cv2.resize(
            matte, (region.width, region.height), interpolation=cv2.INTER_LINEAR) > _MATTE_THRESHOLD
    return placed


def edit_selection(mask: numpy.ndarray, foreground: numpy.ndarray, area: numpy.ndarray) -> numpy.ndarray:
    painted = mask > 0
    inside = foreground & (area > 0)
    count, labels = cv2.connectedComponents(inside.astype(numpy.uint8))
    touching = numpy.unique(labels[painted & inside])
    attached = numpy.isin(labels, touching[touching > 0]) if count > 1 else numpy.zeros_like(painted)
    return painted | attached


def _edited_window(painter: EditPainter, matting: Matting, canvas: numpy.ndarray, task: PaintingTask,
                   mask: numpy.ndarray, reference: numpy.ndarray, character: TrainedCharacter,
                   config: EditPaintingConfig, seed: int) -> tuple[InpaintWindow, numpy.ndarray, numpy.ndarray]:
    window = inpaint_window(task.box, canvas.shape, config.context_ratio, config.render_pixels)
    area = edit_area(mask, task, config)
    scene = window_image(canvas, window)
    painter.use(task.slug)
    painted = painter.paint(EditRequest(scene=scene, area=window_mask(area, window), references=(reference,),
                                        instruction=edit_instruction(config, character),
                                        seed=seed + task.person_index))
    if painted.shape != scene.shape:
        raise ValueError(f"edit painter returned {painted.shape} for a {scene.shape} window: "
                         f"{task.photo_stem} p{task.person_index}")
    foreground = placed_matte(matting.cut_out(painted)[:, :, 3], window, canvas.shape)
    return window, painted, edit_selection(mask, foreground, area)


def edited_photo(painter: EditPainter, matting: Matting, photo: numpy.ndarray,
                 sequence: tuple[tuple[PaintingTask, numpy.ndarray], ...], references: dict[str, numpy.ndarray],
                 characters: dict[str, TrainedCharacter], config: EditPaintingConfig, feather_pixels: int,
                 seed: int) -> EditedPhoto:
    canvas = photo
    union = numpy.zeros(photo.shape[:2], dtype=bool)
    for task, mask in sequence:
        window, painted, kept = _edited_window(painter, matting, canvas, task, mask, references[task.slug],
                                               characters[task.slug], config, seed)
        canvas = blended_back(canvas, painted, window, paste_alpha(kept, window, feather_pixels))
        union |= kept
    return EditedPhoto(canvas=canvas, painted_area=union)


def finished_photo(edited: EditedPhoto, cleared: numpy.ndarray, cleanup: CleanupConfig,
                   feather_pixels: int) -> numpy.ndarray:
    if not cleanup.during_depict:
        return edited.canvas
    return cleaned(edited.canvas, cleared, edited.painted_area, cleanup, feather_pixels)
