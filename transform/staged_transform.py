from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy
import torch

from codex.character_matcher import usable_characters
from codex.character_models import PersonDescription
from codex.character_store import CharacterStore
from reference_builder.background_remover import BackgroundRemover
from sharedkernel.clients.anthropic_client import StructuredExtractionClient
from sharedkernel.logger import get_logger
from sharedkernel.utils.paths import ensure_directory
from transform.background_plate import render_plate
from transform.character_blending import toned_into_scene, with_contact_shadow
from transform.character_isolator import isolated_figure
from transform.character_prompt import build_character_prompt
from transform.character_renderer import CHARACTER_NEGATIVE_PROMPT
from transform.painting_plan import PaintingTask, read_plan, write_plan
from transform.person_compositor import paste_character, with_people_removed
from transform.person_describer import build_system_prompt, describe_person
from transform.person_detector import PersonDetector
from transform.person_eraser import dilated
from transform.person_models import PersonInstance
from transform.qwen_editor import EncodedPrompt, QwenEditor, QwenEmbeddedPainter, QwenPromptEncoder
from transform.transform_config import (DescriptionConfig, MatchingConfig, RenderingConfig, SegmentationConfig,
                                        TransformPaths)

LOGGER = get_logger("transform.staged_transform")

PLAN_FILE_NAME = "plan.toml"
PROMPTS_FILE_NAME = "prompts.pt"
PLATES_DIR_NAME = "plates"
RENDERS_DIR_NAME = "renders"
_PHOTO_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})


@dataclass(frozen=True)
class _PhotoPlan:
    image_path: Path
    image: numpy.ndarray
    people: tuple[PersonInstance, ...]
    descriptions: dict[int, PersonDescription]


def _released() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def _free_gigabytes() -> float:
    return torch.cuda.mem_get_info()[0] / 1e9


def _photo_paths(input_dir: Path) -> tuple[Path, ...]:
    return tuple(sorted(path for path in input_dir.iterdir() if path.suffix.lower() in _PHOTO_SUFFIXES))


def plate_path(output_dir: Path, photo_stem: str) -> Path:
    return output_dir / PLATES_DIR_NAME / f"{photo_stem}_plate.png"


def render_path(output_dir: Path, task: PaintingTask) -> Path:
    return output_dir / RENDERS_DIR_NAME / f"{task.photo_stem}_person{task.person_index}.png"


def _planned_photo(detector: PersonDetector, client: StructuredExtractionClient, system_prompt: str,
                   image_path: Path) -> _PhotoPlan | None:
    image = cv2.imread(str(image_path))
    if image is None:
        LOGGER.warning("unreadable photograph: path=%s", image_path)
        return None
    people = detector.detect(image)
    descriptions = {}
    for person in people:
        answer = describe_person(client, system_prompt, image, person)
        if answer is not None:
            descriptions[person.person_index] = answer[0]
    LOGGER.info("photo planned: path=%s people=%d described=%d", image_path.name, len(people), len(descriptions))
    return _PhotoPlan(image_path=image_path, image=image, people=people, descriptions=descriptions) \
        if descriptions else None


def _people_mask(plan: _PhotoPlan, dilation_ratio: float) -> numpy.ndarray:
    mask = numpy.zeros(plan.image.shape[:2], dtype=numpy.uint8)
    for person in plan.people:
        if person.person_index in plan.descriptions:
            mask |= dilated(person.mask, dilation_ratio)
    return mask


def _erase_people(plans: tuple[_PhotoPlan, ...], rendering: RenderingConfig, output_dir: Path) -> None:
    editor = None
    for plan in plans:
        already_erased = cv2.imread(str(plate_path(output_dir, plan.image_path.stem)))
        if already_erased is not None and already_erased.shape == plan.image.shape:
            LOGGER.info("plate reused: path=%s", plan.image_path.name)
            continue
        if editor is None:
            editor = QwenEditor(rendering)
        erased = with_people_removed(
                plan.image,
                render_plate(editor, plan.image, rendering.seed, rendering.plate_samples),
                _people_mask(plan, rendering.erase_dilation_ratio),
                rendering.plate_feather_pixels,
        )
        cv2.imwrite(str(plate_path(output_dir, plan.image_path.stem)), erased)
        LOGGER.info("people erased: path=%s", plan.image_path.name)
    del editor
    _released()


def _farthest_first(plan: _PhotoPlan) -> tuple[PersonInstance, ...]:
    described = tuple(person for person in plan.people if person.person_index in plan.descriptions)
    return tuple(sorted(described, key=lambda person: person.pixel_area))


def _painting_tasks(plans: tuple[_PhotoPlan, ...], token: str) -> tuple[PaintingTask, ...]:
    return tuple(
            PaintingTask(
                    photo_stem=plan.image_path.stem,
                    person_index=person.person_index,
                    box=person.box,
                    prompt=build_character_prompt(plan.descriptions[person.person_index], token),
            )
            for plan in plans for person in _farthest_first(plan)
    )


def encode_stage(input_dir: Path, output_dir: Path, token: str, paths: TransformPaths,
                 segmentation: SegmentationConfig, description: DescriptionConfig, matching: MatchingConfig,
                 rendering: RenderingConfig) -> tuple[PaintingTask, ...]:
    for directory in (output_dir, output_dir / PLATES_DIR_NAME, output_dir / RENDERS_DIR_NAME):
        ensure_directory(directory)
    characters = usable_characters(
            tuple(CharacterStore(paths.characters_dir).load_all()), matching.allow_thin_coverage)
    client = StructuredExtractionClient(
            api_key=description.api_key,
            model=description.model,
            max_tokens=description.max_tokens,
            effort=description.effort,
    )
    system_prompt = build_system_prompt(characters)
    detector = PersonDetector(segmentation)
    plans = tuple(
            plan for plan in
            (_planned_photo(detector, client, system_prompt, path) for path in _photo_paths(input_dir))
            if plan is not None
    )
    del detector
    _released()
    LOGGER.info("planning finished: photos=%d", len(plans))

    _erase_people(plans, rendering, output_dir)
    tasks = _painting_tasks(plans, token)
    encoder = QwenPromptEncoder(rendering)
    LOGGER.info("prompt encoder on gpu: free_gb=%.1f", _free_gigabytes())
    encoded = {prompt: encoder.encode(prompt)
               for prompt in (CHARACTER_NEGATIVE_PROMPT,) + tuple({task.prompt for task in tasks})}
    torch.save(encoded, output_dir / PROMPTS_FILE_NAME)
    write_plan(output_dir / PLAN_FILE_NAME, tasks)
    LOGGER.info("encoding finished: tasks=%d prompts=%d", len(tasks), len(encoded))
    return tasks


def paint_stage(output_dir: Path, lora_path: Path, rendering: RenderingConfig) -> int:
    tasks = read_plan(output_dir / PLAN_FILE_NAME)
    encoded: dict[str, EncodedPrompt] = torch.load(output_dir / PROMPTS_FILE_NAME, weights_only=False)
    ensure_directory(output_dir / RENDERS_DIR_NAME)
    painter = None
    painted = 0
    for task in tasks:
        if cv2.imread(str(render_path(output_dir, task))) is not None:
            LOGGER.info("render reused: photo=%s person=%d", task.photo_stem, task.person_index)
            continue
        if painter is None:
            painter = QwenEmbeddedPainter(rendering, lora_path)
        LOGGER.info("painting: photo=%s person=%d box=%dx%d free_gb=%.1f", task.photo_stem, task.person_index,
                    task.box.width, task.box.height, _free_gigabytes())
        rendered = painter.paint(encoded[task.prompt], encoded[CHARACTER_NEGATIVE_PROMPT],
                                 task.box.width, task.box.height, rendering.seed + task.person_index)
        cv2.imwrite(str(render_path(output_dir, task)), rendered)
        painted += 1
        torch.cuda.empty_cache()
    LOGGER.info("painting finished: painted=%d reused=%d", painted, len(tasks) - painted)
    return painted


def _composited_photo(detector: PersonDetector, remover: BackgroundRemover, plate: numpy.ndarray,
                      tasks: tuple[PaintingTask, ...], output_dir: Path,
                      rendering: RenderingConfig) -> numpy.ndarray:
    composited = plate
    for task in tasks:
        rendered = cv2.imread(str(render_path(output_dir, task)))
        if rendered is None:
            LOGGER.warning("render missing: photo=%s person=%d", task.photo_stem, task.person_index)
            continue
        figure = isolated_figure(remover.cut_out(rendered), detector.detect(rendered), rendering.figure_reach_ratio)
        toned = toned_into_scene(figure, composited, task.box, rendering.scene_tone_strength)
        composited, covered = paste_character(composited, toned, task.box)
        composited = with_contact_shadow(composited, covered, rendering.shadow_darkness)
    return composited


def composite_stage(output_dir: Path, segmentation: SegmentationConfig, rendering: RenderingConfig) -> int:
    tasks_by_photo: dict[str, list[PaintingTask]] = {}
    for task in read_plan(output_dir / PLAN_FILE_NAME):
        tasks_by_photo.setdefault(task.photo_stem, []).append(task)
    detector = PersonDetector(segmentation)
    remover = BackgroundRemover()
    finished = 0
    for photo_stem, tasks in tasks_by_photo.items():
        plate = cv2.imread(str(plate_path(output_dir, photo_stem)))
        if plate is None:
            LOGGER.warning("plate missing: photo=%s", photo_stem)
            continue
        composited = _composited_photo(detector, remover, plate, tuple(tasks), output_dir, rendering)
        cv2.imwrite(str(output_dir / f"{photo_stem}.png"), composited)
        finished += 1
        LOGGER.info("photo finished: photo=%s people=%d", photo_stem, len(tasks))
    return finished
