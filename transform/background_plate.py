from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy

if TYPE_CHECKING:
    from transform.qwen_editor import QwenEditor

_PLATE_PROMPT = ("Remove every person from the photograph. Leave the place empty: the same room or street, "
                 "the same walls, floor, furniture, vehicles and objects, the same camera angle, the same "
                 "lighting and the same colours. Fill in whatever the people were covering with more of the "
                 "surface behind them, and add nothing that is not already in the photograph. "
                 "Change nothing else. Keep it a photograph.")
_NEGATIVE_PROMPT = ("people, person, face, hands, new objects, added furniture, invented props, clutter, "
                    "cartoon, drawing, text, watermark")


def agreed_pixels(plates: tuple[numpy.ndarray, ...]) -> numpy.ndarray:
    return numpy.median(numpy.stack(plates), axis=0).astype(numpy.uint8)


def render_plate(editor: "QwenEditor", photo: numpy.ndarray, seed: int, sample_count: int) -> numpy.ndarray:
    height, width = photo.shape[:2]
    plates = tuple(
            cv2.resize(editor.edit((photo,), _PLATE_PROMPT, _NEGATIVE_PROMPT, width, height, seed + sample),
                       (width, height))
            for sample in range(max(1, sample_count))
    )
    return agreed_pixels(plates)
