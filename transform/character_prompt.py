from __future__ import annotations

from dataclasses import dataclass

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


DEPTH_STYLE_PHRASE = "flat cartoon character with heavy black outlines inside a real photograph"
CLOSE_UP_PHRASE = "close-up of the head and shoulders"
DEPTH_UPPER_BODY_PHRASE = "upper body"


@dataclass(frozen=True)
class CloseUpRule:
    whole_figure_min_aspect: float
    area_ratio: float
    head_ratio: float

    def applies(self, box: BoundingBox, head: BoundingBox | None, photo_shape: tuple[int, ...]) -> bool:
        photo_height, photo_width = photo_shape[:2]
        if head is not None:
            return head.height >= self.head_ratio * photo_height
        large = box.width * box.height >= self.area_ratio * photo_width * photo_height
        return large and not shows_whole_figure(box, photo_height, self.whole_figure_min_aspect)


def depth_framing(box: BoundingBox, head: BoundingBox | None, photo_shape: tuple[int, ...],
                  close_up: CloseUpRule) -> str:
    if close_up.applies(box, head, photo_shape):
        return CLOSE_UP_PHRASE
    if shows_whole_figure(box, photo_shape[0], close_up.whole_figure_min_aspect):
        return WHOLE_FIGURE_PHRASE
    return DEPTH_UPPER_BODY_PHRASE


def build_depth_prompt(description: PersonDescription, subject: str, framing: str) -> str:
    return (f"{subject}, {description.pose}, facing {description.facing}, {framing}, empty hands, "
            f"{DEPTH_STYLE_PHRASE}")
