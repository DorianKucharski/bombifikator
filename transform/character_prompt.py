from __future__ import annotations

from codex.character_models import PersonDescription
from codex.drawing_style import STYLE_PHRASE
from sharedkernel.utils.geometry import BoundingBox

WHOLE_FIGURE_PHRASE = "full figure"
UPPER_BODY_PHRASE = "upper body from the waist up, the body continues past the bottom edge of the frame"
HEADROOM_PHRASE = "empty space above the head"
_BOTTOM_EDGE_RATIO = 0.02


def touches_bottom(box: BoundingBox, photo_height: int) -> bool:
    return box.bottom >= photo_height * (1.0 - _BOTTOM_EDGE_RATIO)


def shows_whole_figure(box: BoundingBox, photo_height: int, min_aspect: float) -> bool:
    return not touches_bottom(box, photo_height) and box.height >= min_aspect * box.width


def build_character_prompt(description: PersonDescription, subject: str, whole_figure: bool = True) -> str:
    framing = WHOLE_FIGURE_PHRASE if whole_figure else UPPER_BODY_PHRASE
    return (f"{subject}, {description.pose}, facing {description.facing}, "
            f"{framing}, {HEADROOM_PHRASE}, empty hands, no props, no scenery, {STYLE_PHRASE}")


SCENE_STYLE_PHRASE = ("cartoon character with black outlines standing inside a real photograph, lit by the "
                      "light of the room, soft shading and natural shadows, colours matching the photo")


def build_scene_prompt(description: PersonDescription, subject: str) -> str:
    return f"{subject}, {description.pose}, facing {description.facing}, empty hands, {SCENE_STYLE_PHRASE}"
