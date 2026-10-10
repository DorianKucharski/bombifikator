from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy

from codex.character_matcher import best_choice, usable_characters
from codex.character_models import Character, PersonDescription
from codex.character_store import CharacterStore
from reference_builder.background_remover import BackgroundRemover
from sharedkernel.clients.anthropic_client import StructuredExtractionClient
from sharedkernel.logger import get_logger
from sharedkernel.utils.paths import ensure_directory
from transform.background_plate import render_plate
from transform.character_blending import toned_into_scene, with_contact_shadow
from transform.character_prompt import build_character_prompt, shows_whole_figure
from transform.character_renderer import paint_character
from transform.lama_inpainter import LamaInpainter
from transform.person_compositor import paste_character, with_people_removed
from transform.person_describer import build_system_prompt, describe_person
from transform.person_detector import PersonDetector
from transform.person_eraser import people_mask
from transform.person_models import CharacterAssignment, PersonInstance
from transform.qwen_painter import QwenCharacterPainter
from transform.transform_config import (CharacterLoraConfig, DescriptionConfig, MatchingConfig, RenderingConfig,
                                        SegmentationConfig, TransformPaths)

LOGGER = get_logger("transform.transform_pipeline")


@dataclass(frozen=True)
class TransformReport:
    output_path: Path
    people_detected: int
    people_described: int
    people_replaced: int
    assignments: tuple[CharacterAssignment, ...]


def _describe_all(client: StructuredExtractionClient, system_prompt: str, image: numpy.ndarray,
                  people: tuple[PersonInstance, ...]) -> dict[int, tuple[PersonDescription, tuple[str, ...]]]:
    described = {}
    for person in people:
        answer = describe_person(client, system_prompt, image, person)
        if answer is not None:
            described[person.person_index] = answer
            LOGGER.info("person described: person=%d sex=%s outfit=%s choices=%s",
                        person.person_index, answer[0].sex.value, answer[0].outfit, ", ".join(answer[1]))
    return described


def _assign_characters(characters_by_slug: dict[str, Character],
                       described: dict[int, tuple[PersonDescription, tuple[str, ...]]],
                       ) -> tuple[CharacterAssignment, ...]:
    chosen = {
        person_index: best_choice(slugs, characters_by_slug, description)
        for person_index, (description, slugs) in described.items()
    }
    return tuple(
            CharacterAssignment(person_index=person_index, slug=slug)
            for person_index, slug in sorted(chosen.items()) if slug is not None
    )


def _farthest_first(assignments: tuple[CharacterAssignment, ...],
                    people_by_index: dict[int, PersonInstance]) -> tuple[CharacterAssignment, ...]:
    return tuple(sorted(assignments, key=lambda assignment: people_by_index[assignment.person_index].pixel_area))


def transform_photo(
        image_path: Path,
        output_path: Path,
        paths: TransformPaths,
        segmentation: SegmentationConfig,
        description: DescriptionConfig,
        matching: MatchingConfig,
        rendering: RenderingConfig,
        loras: CharacterLoraConfig,
) -> TransformReport:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"unreadable photograph {image_path}")

    detector = PersonDetector(segmentation)
    people = detector.detect(image)
    LOGGER.info("people detected: count=%d", len(people))
    if not people:
        raise ValueError(f"no person found on {image_path}")

    client = StructuredExtractionClient(
            api_key=description.api_key,
            model=description.model,
            max_tokens=description.max_tokens,
            effort=description.effort,
    )
    trained = loras.by_slug()
    characters = tuple(
            character for character in
            usable_characters(tuple(CharacterStore(paths.characters_dir).load_all()), matching.allow_thin_coverage)
            if character.slug in trained
    )
    if not characters:
        raise ValueError(f"no character from transform.characters found in {paths.characters_dir}")
    characters_by_slug = {character.slug: character for character in characters}

    described = _describe_all(client, build_system_prompt(characters), image, people)
    assignments = _assign_characters(characters_by_slug, described)
    people_by_index = {person.person_index: person for person in people}
    if not assignments:
        raise ValueError(f"no person on {image_path} was matched to a trained character")

    painter = QwenCharacterPainter(rendering, loras.restricted_to(
            frozenset(assignment.slug for assignment in assignments)).characters)
    remover = BackgroundRemover()
    replaceable = tuple(people_by_index[assignment.person_index] for assignment in assignments)
    people_to_erase = people_mask(image.shape[:2], replaceable, rendering.erase_dilation_ratio)
    inpainter = LamaInpainter(paths.weights_dir, rendering.device)
    composited = with_people_removed(
            image,
            render_plate(inpainter, image, people_to_erase, rendering),
            people_to_erase,
            rendering.plate_feather_pixels,
    )
    replaced = 0
    covered_by_characters = numpy.zeros(image.shape[:2], dtype=bool)
    for assignment in _farthest_first(assignments, people_by_index):
        token = trained[assignment.slug].token
        painter.use(assignment.slug)
        person = people_by_index[assignment.person_index]
        rendered = paint_character(
                painter,
                build_character_prompt(described[assignment.person_index][0], trained[assignment.slug].subject,
                                       shows_whole_figure(person.box, image.shape[0],
                                                          rendering.whole_figure_min_aspect)),
                person.box.width,
                int(round(person.box.height * (1.0 + rendering.render_headroom_ratio))),
                rendering.seed + assignment.person_index,
        )
        toned = toned_into_scene(
                remover.cut_out(rendered), image, person.box, rendering.scene_tone_strength)
        composited, covered = paste_character(composited, toned, person.box, person.mask,
                                              rendering.silhouette_margin_ratio, rendering.free_top_ratio)
        composited = with_contact_shadow(composited, covered, rendering.shadow_darkness)
        covered_by_characters |= covered
        replaced += 1
        LOGGER.info("person replaced: person=%d slug=%s token=%s box=%dx%d",
                    assignment.person_index, assignment.slug, token, person.box.width, person.box.height)

    residual = ((people_to_erase > 0) & ~covered_by_characters).astype(numpy.uint8)
    composited = with_people_removed(composited, render_plate(inpainter, composited, residual, rendering), residual,
                                     rendering.plate_feather_pixels)

    ensure_directory(output_path.parent)
    cv2.imwrite(str(output_path), composited)
    return TransformReport(
            output_path=output_path,
            people_detected=len(people),
            people_described=len(described),
            people_replaced=replaced,
            assignments=assignments,
    )
