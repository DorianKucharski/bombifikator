from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy

from sharedkernel.utils.geometry import BoundingBox
from transform.background_plate import render_plate
from transform.person_compositor import with_people_removed
from transform.scene_inpainting import inpaint_window, pasted_back, window_image, window_mask
from transform.transform_config import RenderingConfig

if TYPE_CHECKING:
    from transform.lama_inpainter import LamaInpainter
    from transform.qwen_painter import EncodedPrompt, QwenBackgroundFiller

FILL_PROMPT = ("realistic photograph of the room behind, continue the surrounding walls, floor and furniture, "
               "natural lighting, sharp detail, nobody in this area")
FILL_NEGATIVE_PROMPT = "person, people, human, face, body, hands, cartoon, drawing, illustration, character, blur"


def hole_to_fill(residual: numpy.ndarray, covered: numpy.ndarray, grow_pixels: int) -> numpy.ndarray:
    kernel = numpy.ones((2 * grow_pixels + 1, 2 * grow_pixels + 1), numpy.uint8)
    return (cv2.dilate(residual.astype(numpy.uint8), kernel) > 0) & ~covered


def with_residue_relaid(inpainter: "LamaInpainter", plate: numpy.ndarray, hole: numpy.ndarray,
                        rendering: RenderingConfig) -> numpy.ndarray:
    if not hole.any():
        return plate
    return with_people_removed(plate, render_plate(inpainter, plate, hole, rendering), hole,
                               rendering.plate_feather_pixels)


def _bounds(mask: numpy.ndarray) -> BoundingBox:
    rows, columns = numpy.nonzero(mask)
    return BoundingBox(left=int(columns.min()), top=int(rows.min()), right=int(columns.max()) + 1,
                       bottom=int(rows.max()) + 1)


def refilled(filler: "QwenBackgroundFiller", photo: numpy.ndarray, hole: numpy.ndarray, covered: numpy.ndarray,
             encoded: dict[str, "EncodedPrompt"], rendering: RenderingConfig, seed: int) -> numpy.ndarray:
    if not hole.any():
        return photo
    window = inpaint_window(_bounds(hole), photo.shape, rendering.fill_context_ratio, rendering.fill_pixels)
    painted = filler.fill(encoded[FILL_PROMPT], encoded[FILL_NEGATIVE_PROMPT], window_image(photo, window),
                          window_mask(hole, window), seed)
    blended = pasted_back(photo, painted, hole, window, rendering.plate_feather_pixels)
    return numpy.where(covered[:, :, None], photo, blended)
