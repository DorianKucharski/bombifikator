from __future__ import annotations

from codex.character_models import PersonDescription
from codex.drawing_style import STYLE_PHRASE


def build_character_prompt(description: PersonDescription, subject: str) -> str:
    return (f"{subject}, {description.pose}, facing {description.facing}, "
            f"full figure, empty hands, no props, no scenery, {STYLE_PHRASE}")


SCENE_STYLE_PHRASE = "flat cel shaded cartoon character with heavy black outlines"


def build_scene_prompt(description: PersonDescription, subject: str) -> str:
    return f"{subject}, {description.pose}, facing {description.facing}, empty hands, {SCENE_STYLE_PHRASE}"
