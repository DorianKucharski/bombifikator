from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy
import torch

from codex.character_matcher import best_choice, usable_characters
from codex.character_models import Character, PersonDescription
from codex.character_store import CharacterStore
from reference_builder.background_remover import BackgroundRemover
from sharedkernel.clients.anthropic_client import StructuredExtractionClient
from sharedkernel.logger import get_logger
from sharedkernel.utils.geometry import BoundingBox
from sharedkernel.utils.paths import ensure_directory
from transform.background_plate import render_plate
from transform.character_blending import toned_into_scene, with_contact_shadow
from transform.character_prompt import (build_character_prompt, build_depth_prompt, build_scene_prompt,
                                        CloseUpRule, depth_framing, shows_whole_figure, touches_bottom)
from transform.character_renderer import CHARACTER_NEGATIVE_PROMPT
from transform.close_up import CloseUpZoom
from transform.depict_debug import write_depict_debug, write_order, write_protection
from transform.edit_painting import edited_photo, finished_photo, reference_image, reference_path
from transform.depth_occlusion import nearer_than_person
from transform.depth_painting import (DEPTH_NEGATIVE_PROMPT, control_image, found_head, head_region, matte_selection,
                                      owned_by_nearer, paint_mask, softened_within)
from transform.latent_lock import LatentLock
from transform.lama_inpainter import LamaInpainter
from transform.patch_cleanup import cleaned
from transform.painting_plan import PaintingTask, read_plan, write_plan
from transform.head_locator import HeadLocator, isolated, on_white
from transform.person_compositor import (HeadFit, PlacedCharacter, behind, pasted, placed_on_canvas,
                                          trimmed_character, with_faded_cuts, with_people_removed,
                                          within_silhouette)
from transform.person_describer import build_system_prompt, describe_person
from transform.person_detector import PersonDetector
from transform.person_eraser import dilated, people_mask
from transform.person_models import PersonInstance
from transform.background_fill import FILL_NEGATIVE_PROMPT, FILL_PROMPT, hole_to_fill, refilled, with_residue_relaid
from transform.qwen_painter import (EncodedPrompt, QwenBackgroundFiller, QwenDepthPainter, QwenEmbeddedPainter,
                                    QwenPromptEncoder, QwenScenePainter)
from transform.scene_inpainting import (InpaintWindow, blended_back, grown_around, inpaint_window, paste_alpha,
                                         pasted_back, window_image, window_mask)
from transform.second_clear import cleared_again, flat_grey_residue, worth_clearing_again
from transform.qwen_edit_painter import QwenEditPainter
from transform.transform_config import (CharacterLoraConfig, CleanupConfig, DepthPaintingConfig, DescriptionConfig,
                                        EditPaintingConfig, MatchingConfig, RenderingConfig, SegmentationConfig,
                                        TransformPaths)
from transform.warm_models import WarmModels

LOGGER = get_logger("transform.staged_transform")

PLAN_FILE_NAME = "plan.toml"
PROMPTS_FILE_NAME = "prompts.pt"
PLATES_DIR_NAME = "plates"
RENDERS_DIR_NAME = "renders"
MASKS_DIR_NAME = "masks"
DEPTH_DIR_NAME = "depth"
SCENES_DIR_NAME = "scenes"
DEPICTED_DIR_NAME = "depicted"
CLEARED_DIR_NAME = "cleared"
_PHOTO_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})


@dataclass(frozen=True)
class _PhotoPlan:
    image_path: Path
    image: numpy.ndarray
    disparity: numpy.ndarray
    people: tuple[PersonInstance, ...]
    descriptions: dict[int, PersonDescription]
    choices: dict[int, tuple[str, ...]]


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


def mask_path(output_dir: Path, photo_stem: str, person_index: int) -> Path:
    return output_dir / MASKS_DIR_NAME / f"{photo_stem}_person{person_index}.png"


def depth_path(output_dir: Path, photo_stem: str) -> Path:
    return output_dir / DEPTH_DIR_NAME / f"{photo_stem}.npy"


def drawn_path(output_dir: Path, task: PaintingTask) -> Path:
    return output_dir / MASKS_DIR_NAME / f"{task.photo_stem}_person{task.person_index}_drawn.png"


def scene_path(output_dir: Path, photo_stem: str) -> Path:
    return output_dir / SCENES_DIR_NAME / f"{photo_stem}.png"


def depicted_path(output_dir: Path, photo_stem: str) -> Path:
    return output_dir / DEPICTED_DIR_NAME / f"{photo_stem}.png"


def cleared_path(output_dir: Path, photo_stem: str) -> Path:
    return output_dir / CLEARED_DIR_NAME / f"{photo_stem}.png"


def _write_masks(plans: tuple[_PhotoPlan, ...], output_dir: Path) -> None:
    for plan in plans:
        for person in _described_people(plan):
            cv2.imwrite(str(mask_path(output_dir, plan.image_path.stem, person.person_index)),
                        person.mask.astype(numpy.uint8) * 255)


def _write_depths(plans: tuple[_PhotoPlan, ...], output_dir: Path) -> None:
    for plan in plans:
        numpy.save(depth_path(output_dir, plan.image_path.stem), plan.disparity.astype(numpy.float16))


def _planned_photo(detector: PersonDetector, client: StructuredExtractionClient, system_prompt: str,
                   image_path: Path) -> _PhotoPlan | None:
    image = cv2.imread(str(image_path))
    if image is None:
        LOGGER.warning("unreadable photograph: path=%s", image_path)
        return None
    disparity = detector.disparity(image)
    people = detector.detect_in(image, disparity)
    descriptions = {}
    choices = {}
    for person in people:
        answer = describe_person(client, system_prompt, image, person)
        if answer is not None:
            descriptions[person.person_index], choices[person.person_index] = answer
            LOGGER.info("person described: photo=%s person=%d sex=%s outfit=%s choices=%s", image_path.name,
                        person.person_index, answer[0].sex.value, answer[0].outfit, ", ".join(answer[1]))
    LOGGER.info("photo planned: path=%s people=%d described=%d", image_path.name, len(people), len(descriptions))
    return _PhotoPlan(image_path=image_path, image=image, disparity=disparity, people=people,
                      descriptions=descriptions, choices=choices) if descriptions else None


def _described_people(plan: _PhotoPlan) -> tuple[PersonInstance, ...]:
    return tuple(person for person in plan.people if person.person_index in plan.descriptions)


def _erase_people(plans: tuple[_PhotoPlan, ...], weights_dir: Path, rendering: RenderingConfig,
                  output_dir: Path, inpainter: LamaInpainter | None = None) -> None:
    for plan in plans:
        already_erased = cv2.imread(str(plate_path(output_dir, plan.image_path.stem)))
        if already_erased is not None and already_erased.shape == plan.image.shape:
            LOGGER.info("plate reused: path=%s", plan.image_path.name)
            continue
        if inpainter is None:
            inpainter = LamaInpainter(weights_dir, rendering.device)
        mask = people_mask(plan.image.shape[:2], _described_people(plan), rendering.erase_dilation_ratio)
        erased = with_people_removed(
                plan.image,
                render_plate(inpainter, plan.image, mask, rendering),
                mask,
                rendering.plate_feather_pixels,
        )
        cv2.imwrite(str(plate_path(output_dir, plan.image_path.stem)), erased)
        LOGGER.info("people erased: path=%s", plan.image_path.name)
    del inpainter
    _released()


def _shifted(head: BoundingBox, box: BoundingBox) -> BoundingBox:
    return BoundingBox(left=head.left + box.left, top=head.top + box.top, right=head.right + box.left,
                       bottom=head.bottom + box.top)


def _person_heads(plans: tuple[_PhotoPlan, ...], rendering: RenderingConfig,
                  warm_locator: HeadLocator | None = None) -> dict[tuple[str, int], BoundingBox]:
    locator = warm_locator or HeadLocator(rendering)
    heads = {}
    for plan in plans:
        for person in _described_people(plan):
            head = locator.head(isolated(plan.image, person.mask, person.box))
            if head is None:
                LOGGER.info("no head found: photo=%s person=%d", plan.image_path.name, person.person_index)
                continue
            heads[(plan.image_path.stem, person.person_index)] = _shifted(head, person.box)
    del locator
    _released()
    return heads


def _farthest_first(plan: _PhotoPlan) -> tuple[PersonInstance, ...]:
    return tuple(sorted(_described_people(plan), key=lambda person: person.pixel_area))


def _painting_task(plan: _PhotoPlan, person: PersonInstance, characters: dict[str, Character],
                   loras: CharacterLoraConfig, rendering: RenderingConfig,
                   heads: dict[tuple[str, int], BoundingBox], close_up: CloseUpRule) -> PaintingTask | None:
    description = plan.descriptions[person.person_index]
    slug = best_choice(plan.choices[person.person_index], characters, description)
    if slug is None:
        LOGGER.warning("no trained character chosen: photo=%s person=%d choices=%s", plan.image_path.name,
                       person.person_index, ", ".join(plan.choices[person.person_index]))
        return None
    LOGGER.info("character assigned: photo=%s person=%d slug=%s", plan.image_path.name, person.person_index, slug)
    subject = loras.by_slug()[slug].subject
    whole_figure = shows_whole_figure(person.box, plan.image.shape[0], rendering.whole_figure_min_aspect)
    return PaintingTask(
            photo_stem=plan.image_path.stem,
            person_index=person.person_index,
            slug=slug,
            box=person.box,
            prompt=build_character_prompt(description, subject, whole_figure),
            scene_prompt=build_scene_prompt(description, subject),
            depth_prompt=build_depth_prompt(description, subject, depth_framing(
                    person.box, heads.get((plan.image_path.stem, person.person_index)), plan.image.shape,
                    close_up)),
            head=heads.get((plan.image_path.stem, person.person_index)),
    )


def _painting_tasks(plans: tuple[_PhotoPlan, ...], characters: dict[str, Character], loras: CharacterLoraConfig,
                    rendering: RenderingConfig, heads: dict[tuple[str, int], BoundingBox],
                    close_up: CloseUpRule) -> tuple[PaintingTask, ...]:
    tasks = (_painting_task(plan, person, characters, loras, rendering, heads, close_up)
             for plan in plans for person in _farthest_first(plan))
    return tuple(task for task in tasks if task is not None)


def _trained_characters(paths: TransformPaths, matching: MatchingConfig,
                        loras: CharacterLoraConfig) -> tuple[Character, ...]:
    trained_slugs = frozenset(loras.by_slug())
    characters = tuple(
            character for character in
            usable_characters(tuple(CharacterStore(paths.characters_dir).load_all()), matching.allow_thin_coverage)
            if character.slug in trained_slugs
    )
    if not characters:
        raise ValueError(f"no character from transform.characters found in {paths.characters_dir}: "
                         f"{', '.join(sorted(trained_slugs))}")
    return characters


def encode_stage(input_dir: Path, output_dir: Path, paths: TransformPaths, segmentation: SegmentationConfig,
                 description: DescriptionConfig, matching: MatchingConfig, rendering: RenderingConfig,
                 loras: CharacterLoraConfig, depth: DepthPaintingConfig,
                 warm: WarmModels | None = None) -> tuple[PaintingTask, ...]:
    for directory in (output_dir, output_dir / PLATES_DIR_NAME, output_dir / RENDERS_DIR_NAME,
                      output_dir / MASKS_DIR_NAME, output_dir / DEPTH_DIR_NAME):
        ensure_directory(directory)
    characters = _trained_characters(paths, matching, loras)
    LOGGER.info("catalogue: %s", ", ".join(character.slug for character in characters))
    client = StructuredExtractionClient(
            api_key=description.api_key,
            model=description.model,
            max_tokens=description.max_tokens,
            effort=description.effort,
    )
    system_prompt = build_system_prompt(characters)
    detector = warm.detector if warm else PersonDetector(segmentation)
    plans = tuple(
            plan for plan in
            (_planned_photo(detector, client, system_prompt, path) for path in _photo_paths(input_dir))
            if plan is not None
    )
    del detector
    _released()
    LOGGER.info("planning finished: photos=%d", len(plans))

    heads = _person_heads(plans, rendering, warm.head_locator if warm else None)
    _erase_people(plans, paths.weights_dir, rendering, output_dir, warm.inpainter if warm else None)
    _write_masks(plans, output_dir)
    _write_depths(plans, output_dir)
    tasks = _painting_tasks(plans, {character.slug: character for character in characters}, loras, rendering, heads,
                            close_up_rule(rendering, depth))
    encoder = warm.encoder if warm else QwenPromptEncoder(rendering)
    LOGGER.info("prompt encoder on gpu: free_gb=%.1f", _free_gigabytes())
    encoded = {prompt: encoder.encode(prompt)
               for prompt in (CHARACTER_NEGATIVE_PROMPT, FILL_PROMPT, FILL_NEGATIVE_PROMPT, DEPTH_NEGATIVE_PROMPT)
               + tuple({prompt for task in tasks
                        for prompt in (task.prompt, task.scene_prompt, task.depth_prompt)})}
    torch.save(encoded, output_dir / PROMPTS_FILE_NAME)
    write_plan(output_dir / PLAN_FILE_NAME, tasks)
    LOGGER.info("encoding finished: tasks=%d prompts=%d", len(tasks), len(encoded))
    return tasks


def paint_stage(output_dir: Path, loras: CharacterLoraConfig, rendering: RenderingConfig) -> int:
    tasks = tuple(sorted(read_plan(output_dir / PLAN_FILE_NAME), key=lambda task: task.slug))
    planned = loras.restricted_to(frozenset(task.slug for task in tasks))
    encoded: dict[str, EncodedPrompt] = torch.load(output_dir / PROMPTS_FILE_NAME, weights_only=False)
    ensure_directory(output_dir / RENDERS_DIR_NAME)
    painter = None
    painted = 0
    for task in tasks:
        if cv2.imread(str(render_path(output_dir, task))) is not None:
            LOGGER.info("render reused: photo=%s person=%d", task.photo_stem, task.person_index)
            continue
        if painter is None:
            painter = QwenEmbeddedPainter(rendering, planned.characters)
        painter.use(task.slug)
        LOGGER.info("painting: photo=%s person=%d slug=%s box=%dx%d free_gb=%.1f", task.photo_stem,
                    task.person_index, task.slug, task.box.width, task.box.height, _free_gigabytes())
        rendered = painter.paint(encoded[task.prompt], encoded[CHARACTER_NEGATIVE_PROMPT], task.box.width,
                                 int(round(task.box.height * (1.0 + rendering.render_headroom_ratio))),
                                 rendering.seed + task.person_index)
        cv2.imwrite(str(render_path(output_dir, task)), rendered)
        painted += 1
        torch.cuda.empty_cache()
    LOGGER.info("painting finished: painted=%d reused=%d", painted, len(tasks) - painted)
    return painted


def _silhouette(output_dir: Path, task: PaintingTask, shape: tuple[int, int]) -> numpy.ndarray:
    mask = cv2.imread(str(mask_path(output_dir, task.photo_stem, task.person_index)), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != shape:
        LOGGER.warning("mask missing, using the box: photo=%s person=%d", task.photo_stem, task.person_index)
        boxed = numpy.zeros(shape, dtype=bool)
        boxed[task.box.top:task.box.bottom, task.box.left:task.box.right] = True
        return boxed
    return mask > 0


def _cut_out_render(remover: BackgroundRemover, output_dir: Path, task: PaintingTask) -> numpy.ndarray | None:
    rendered = cv2.imread(str(render_path(output_dir, task)))
    if rendered is None:
        LOGGER.warning("render missing: photo=%s person=%d", task.photo_stem, task.person_index)
        return None
    return remover.cut_out(rendered)


def _character_heads(remover: BackgroundRemover, tasks: tuple[PaintingTask, ...], output_dir: Path,
                     rendering: RenderingConfig) -> dict[tuple[str, int], BoundingBox]:
    locator = HeadLocator(rendering)
    heads = {}
    for task in tasks:
        character = _cut_out_render(remover, output_dir, task) if task.head is not None else None
        if character is None:
            continue
        head = locator.head(on_white(trimmed_character(character)))
        if head is None:
            LOGGER.info("no character head found: photo=%s person=%d", task.photo_stem, task.person_index)
            continue
        heads[(task.photo_stem, task.person_index)] = head
    return heads


def _head_fit(task: PaintingTask, character: numpy.ndarray, heads: dict[tuple[str, int], BoundingBox],
              photo_height: int, rendering: RenderingConfig) -> HeadFit | None:
    character_head = heads.get((task.photo_stem, task.person_index))
    whole_figure = shows_whole_figure(task.box, photo_height, rendering.whole_figure_min_aspect)
    if task.head is None or character_head is None or whole_figure:
        return None
    fit = HeadFit(person_head=task.head, character_head=character_head, allowance=rendering.head_allowance,
                  min_ratio=rendering.min_head_scale_ratio)
    height_scale = task.box.height / character.shape[0]
    LOGGER.info("head fit: photo=%s person=%d scale=%.2f of the height match", task.photo_stem, task.person_index,
                fit.scale(height_scale) / height_scale)
    return fit


def _disparity(output_dir: Path, photo_stem: str, shape: tuple[int, int]) -> numpy.ndarray | None:
    path = depth_path(output_dir, photo_stem)
    disparity = numpy.load(path).astype(numpy.float32) if path.exists() else None
    if disparity is None or disparity.shape != shape:
        LOGGER.warning("depth missing, clipping to the silhouette: photo=%s", photo_stem)
        return None
    return disparity


def _clipped(placed: PlacedCharacter, task: PaintingTask, silhouette: numpy.ndarray,
             disparity: numpy.ndarray | None, replaced: numpy.ndarray, rendering: RenderingConfig) -> PlacedCharacter:
    if disparity is None:
        return within_silhouette(placed, silhouette, task.box, rendering.silhouette_margin_ratio,
                                 rendering.free_top_ratio)
    return behind(placed, nearer_than_person(disparity, silhouette, replaced, task.box,
                                             rendering.occlusion_percentile, rendering.occlusion_depth_margin,
                                             rendering.occlusion_opening_ratio))


def _placed_characters(remover: BackgroundRemover, heads: dict[tuple[str, int], BoundingBox],
                       plate: numpy.ndarray, replaced: numpy.ndarray, tasks: tuple[PaintingTask, ...],
                       output_dir: Path, rendering: RenderingConfig) -> list[tuple[PaintingTask, PlacedCharacter]]:
    disparity = _disparity(output_dir, tasks[0].photo_stem, plate.shape[:2])
    placed = []
    for task in tasks:
        character = _cut_out_render(remover, output_dir, task)
        if character is None:
            continue
        bust = not shows_whole_figure(task.box, plate.shape[0], rendering.whole_figure_min_aspect)
        faded = with_faded_cuts(character, rendering.cut_fade_ratio,
                                bust and not touches_bottom(task.box, plate.shape[0]))
        toned = trimmed_character(toned_into_scene(faded, plate, task.box, rendering.scene_tone_strength))
        drawn = placed_on_canvas(toned, task.box, plate.shape[:2], rendering.max_horizontal_stretch,
                                 _head_fit(task, toned, heads, plate.shape[0], rendering))
        placed.append((task, _clipped(drawn, task, _silhouette(output_dir, task, plate.shape[:2]), disparity,
                                      replaced, rendering)))
    return placed


def _visible_enough(placed: list[tuple[PaintingTask, PlacedCharacter]], shape: tuple[int, int],
                    min_fraction: float, min_height: float) -> list[tuple[PaintingTask, PlacedCharacter]]:
    occluders = numpy.zeros(shape, dtype=bool)
    kept = []
    for task, character in reversed(placed):
        fraction = character.visible_fraction(occluders)
        height = character.visible_height(occluders)
        if fraction >= min_fraction and height >= min_height:
            kept.append((task, character))
            occluders |= character.covered
        else:
            LOGGER.info("character dropped as a fragment: photo=%s person=%d visible=%.2f height=%.2f",
                        task.photo_stem, task.person_index, fraction, height)
    return list(reversed(kept))


def _composited_photo(remover: BackgroundRemover, heads: dict[tuple[str, int], BoundingBox],
                      inpainter: LamaInpainter, filler: QwenBackgroundFiller, encoded: dict[str, EncodedPrompt],
                      plate: numpy.ndarray, tasks: tuple[PaintingTask, ...], output_dir: Path,
                      rendering: RenderingConfig) -> numpy.ndarray:
    erased = numpy.zeros(plate.shape[:2], dtype=bool)
    for task in tasks:
        erased |= dilated(_silhouette(output_dir, task, plate.shape[:2]), rendering.erase_dilation_ratio) > 0
    placed = _placed_characters(remover, heads, plate, erased, tasks, output_dir, rendering)
    visible = _visible_enough(placed, plate.shape[:2], rendering.min_visible_fraction, rendering.min_visible_height)
    covered_by_characters = numpy.zeros(plate.shape[:2], dtype=bool)
    for _, character in visible:
        covered_by_characters |= character.covered
    hole = hole_to_fill(erased & ~covered_by_characters, covered_by_characters, rendering.fill_grow_pixels)
    LOGGER.info("residual refilled: photo=%s erased_px=%d hole_px=%d", tasks[0].photo_stem, int(erased.sum()),
                int(hole.sum()))
    composited = with_residue_relaid(inpainter, plate, hole, rendering)
    for task, character in visible:
        composited = with_contact_shadow(pasted(composited, character), character.covered, rendering.shadow_darkness)
        cv2.imwrite(str(drawn_path(output_dir, task)), character.covered.astype(numpy.uint8) * 255)
    return refilled(filler, composited, hole, covered_by_characters, encoded, rendering, rendering.seed)


def _fill_prompts(output_dir: Path) -> dict[str, EncodedPrompt]:
    encoded: dict[str, EncodedPrompt] = torch.load(output_dir / PROMPTS_FILE_NAME, weights_only=False)
    if FILL_PROMPT not in encoded or FILL_NEGATIVE_PROMPT not in encoded:
        raise ValueError(f"{output_dir / PROMPTS_FILE_NAME} has no background fill prompts: rerun 'transform encode'")
    return encoded


def composite_stage(output_dir: Path, weights_dir: Path, rendering: RenderingConfig) -> int:
    tasks_by_photo: dict[str, list[PaintingTask]] = {}
    for task in read_plan(output_dir / PLAN_FILE_NAME):
        tasks_by_photo.setdefault(task.photo_stem, []).append(task)
    encoded = _fill_prompts(output_dir)
    remover = BackgroundRemover()
    filler = QwenBackgroundFiller(rendering)
    inpainter = LamaInpainter(weights_dir, rendering.residue_device)
    heads = _character_heads(remover, tuple(task for tasks in tasks_by_photo.values() for task in tasks), output_dir,
                             rendering)
    finished = 0
    for photo_stem, tasks in tasks_by_photo.items():
        plate = cv2.imread(str(plate_path(output_dir, photo_stem)))
        if plate is None:
            LOGGER.warning("plate missing: photo=%s", photo_stem)
            continue
        composited = _composited_photo(remover, heads, inpainter, filler, encoded, plate, tuple(tasks), output_dir,
                                        rendering)
        torch.cuda.empty_cache()
        cv2.imwrite(str(output_dir / f"{photo_stem}.png"), composited)
        finished += 1
        LOGGER.info("photo finished: photo=%s people=%d", photo_stem, len(tasks))
    return finished


def _blend_mask(output_dir: Path, task: PaintingTask, rendering: RenderingConfig) -> numpy.ndarray | None:
    drawn = cv2.imread(str(drawn_path(output_dir, task)), cv2.IMREAD_GRAYSCALE)
    if drawn is None or not drawn.any():
        return None
    return grown_around(drawn > 0, task.box, rendering.scene_mask_dilation_ratio)


def _painted_scene(painter: QwenScenePainter, composite: numpy.ndarray, tasks: tuple[PaintingTask, ...],
                   encoded: dict[str, EncodedPrompt], output_dir: Path, rendering: RenderingConfig) -> numpy.ndarray:
    canvas = composite
    for task in tasks:
        mask = _blend_mask(output_dir, task, rendering)
        if mask is None:
            continue
        window = inpaint_window(task.box, canvas.shape, rendering.scene_context_ratio, rendering.render_pixels)
        painter.use(task.slug)
        LOGGER.info("painting into scene: photo=%s person=%d slug=%s window=%dx%d", task.photo_stem,
                    task.person_index, task.slug, window.render_width, window.render_height)
        painted = painter.paint(encoded[task.scene_prompt], encoded[CHARACTER_NEGATIVE_PROMPT],
                                window_image(canvas, window), window_mask(mask, window),
                                rendering.seed + task.person_index)
        canvas = pasted_back(canvas, painted, mask, window, rendering.plate_feather_pixels)
        torch.cuda.empty_cache()
    return canvas


def scene_stage(output_dir: Path, loras: CharacterLoraConfig, rendering: RenderingConfig) -> int:
    tasks = read_plan(output_dir / PLAN_FILE_NAME)
    encoded: dict[str, EncodedPrompt] = torch.load(output_dir / PROMPTS_FILE_NAME, weights_only=False)
    ensure_directory(output_dir / SCENES_DIR_NAME)
    tasks_by_photo: dict[str, list[PaintingTask]] = {}
    for task in tasks:
        tasks_by_photo.setdefault(task.photo_stem, []).append(task)
    painter = None
    finished = 0
    for photo_stem, photo_tasks in tasks_by_photo.items():
        if scene_path(output_dir, photo_stem).is_file():
            LOGGER.info("scene reused: photo=%s", photo_stem)
            continue
        composite = cv2.imread(str(output_dir / f"{photo_stem}.png"))
        if composite is None:
            LOGGER.warning("composite missing, run 'transform composite' first: photo=%s", photo_stem)
            continue
        if painter is None:
            painter = QwenScenePainter(rendering, loras.restricted_to(
                    frozenset(task.slug for task in tasks)).characters)
        scene = _painted_scene(painter, composite, tuple(photo_tasks), encoded, output_dir, rendering)
        cv2.imwrite(str(scene_path(output_dir, photo_stem)), scene)
        finished += 1
        LOGGER.info("scene finished: photo=%s people=%d", photo_stem, len(photo_tasks))
    return finished


def _farthest_tasks_first(tasks: tuple[PaintingTask, ...], disparity: numpy.ndarray,
                          silhouettes: dict[int, numpy.ndarray]) -> tuple[PaintingTask, ...]:
    def median_disparity(task: PaintingTask) -> float:
        silhouette = silhouettes[task.person_index]
        return float(numpy.median(disparity[silhouette])) if silhouette.any() else 0.0
    return tuple(sorted(tasks, key=median_disparity))


def close_up_rule(rendering: RenderingConfig, depth: DepthPaintingConfig) -> CloseUpRule:
    return CloseUpRule(whole_figure_min_aspect=rendering.whole_figure_min_aspect,
                       area_ratio=depth.close_up_area_ratio, head_ratio=depth.close_up_head_ratio)


def _painted_window(painter: QwenDepthPainter, task: PaintingTask, encoded: dict[str, EncodedPrompt],
                    canvas: numpy.ndarray, mask: numpy.ndarray, window: InpaintWindow, control: numpy.ndarray,
                    rendering: RenderingConfig, depth: DepthPaintingConfig,
                    protected: numpy.ndarray) -> tuple[numpy.ndarray, tuple[LatentLock, ...]]:
    close_up = close_up_rule(rendering, depth).applies(task.box, task.head, canvas.shape)
    scale = depth.close_up_conditioning_scale if close_up else depth.conditioning_scale
    seed = rendering.seed + task.person_index
    positive, negative = encoded[task.depth_prompt], encoded[DEPTH_NEGATIVE_PROMPT]
    scene, area = window_image(canvas, window), window_mask(mask, window)
    lock = LatentLock.projected(protected, window, area)
    options = {"locked": lock.locked} if depth.paint_order == "nearest_first" else {}
    if not (close_up and depth.two_pass_close_up):
        return painter.paint(positive, negative, scene, area, control, scale, seed, **options), (lock,)

    head = found_head(task.box, task.head, depth)
    zoom = CloseUpZoom.for_head(window, head.height, depth.target_head_ratio)
    zoom_area = zoom.mask(mask)
    zoom_lock = LatentLock.projected(protected, window, zoom_area, zoom.scale)
    zoom_options = {"locked": zoom_lock.locked} if options else {}
    first = painter.paint(positive, negative, zoom.scene(canvas), zoom_area, zoom.control(control), scale, seed,
                          **zoom_options)
    enlarged = numpy.where(area[:, :, None] > 0, zoom.enlarged(first), scene)
    if depth.refine_strength == 0:
        return enlarged, (zoom_lock,)
    refined = painter.paint(positive, negative, enlarged, area, control, scale, seed,
                            strength=depth.refine_strength, **options)
    return refined, (zoom_lock, lock)


def _cleared_photo(inpainter: LamaInpainter, photo: numpy.ndarray, tasks: tuple[PaintingTask, ...],
                   output_dir: Path, rendering: RenderingConfig, depth: DepthPaintingConfig) -> numpy.ndarray:
    people = numpy.zeros(photo.shape[:2], dtype=numpy.uint8)
    for task in tasks:
        people |= grown_around(_silhouette(output_dir, task, photo.shape[:2]), task.box, depth.clear_growth_ratio)
    cleared = with_people_removed(photo, render_plate(inpainter, photo, people, rendering), people,
                                  rendering.plate_feather_pixels)
    if not depth.second_clear:
        return cleared
    residue = flat_grey_residue(cleared, people, depth)
    if not worth_clearing_again(residue, people, depth):
        LOGGER.info("second clear skipped: photo=%s residue=%d area=%d", tasks[0].photo_stem, int(residue.sum()),
                    int((people > 0).sum()))
        return cleared
    LOGGER.info("grey residue cleared again: photo=%s pixels=%d", tasks[0].photo_stem, int(residue.sum()))
    return cleared_again(inpainter, cleared, residue, rendering)


def _clear_people(photos: dict[str, Path], tasks_by_photo: dict[str, list[PaintingTask]], output_dir: Path,
                  weights_dir: Path, rendering: RenderingConfig, depth: DepthPaintingConfig,
                  inpainter: LamaInpainter | None = None) -> None:
    ensure_directory(output_dir / CLEARED_DIR_NAME)
    for photo_stem, photo_tasks in tasks_by_photo.items():
        if photo_stem not in photos or cleared_path(output_dir, photo_stem).is_file():
            continue
        if inpainter is None:
            inpainter = LamaInpainter(weights_dir, rendering.device)
        photo = cv2.imread(str(photos[photo_stem]))
        cleared = _cleared_photo(inpainter, photo, tuple(photo_tasks), output_dir, rendering, depth)
        cv2.imwrite(str(cleared_path(output_dir, photo_stem)), cleared)
        LOGGER.info("people cleared: photo=%s people=%d", photo_stem, len(photo_tasks))
    del inpainter
    _released()


def _painting_sequence(tasks: tuple[PaintingTask, ...], disparity: numpy.ndarray, output_dir: Path,
                       depth: DepthPaintingConfig) -> tuple[tuple[PaintingTask, numpy.ndarray], ...]:
    silhouettes = {task.person_index: _silhouette(output_dir, task, disparity.shape[:2]) for task in tasks}
    ordered = _farthest_tasks_first(tasks, disparity, silhouettes)
    owned = owned_by_nearer(tuple(silhouettes[task.person_index] for task in ordered))
    nearest_first = depth.paint_order == "nearest_first"
    nearer = numpy.zeros(disparity.shape[:2], dtype=bool)
    sequence = []
    for task, silhouette in zip(reversed(ordered), reversed(owned), strict=True):
        head = found_head(task.box, task.head, depth)
        mask = paint_mask(silhouette, task.box, head, depth, task.slug, nearer)
        sequence.append((task, mask))
        nearer |= silhouette
    return tuple(sequence if nearest_first else reversed(sequence))


def _depicted_photo(painter: QwenDepthPainter, remover: BackgroundRemover, cleared: numpy.ndarray,
                    disparity: numpy.ndarray, tasks: tuple[PaintingTask, ...], encoded: dict[str, EncodedPrompt],
                    output_dir: Path, rendering: RenderingConfig, depth: DepthPaintingConfig,
                    cleanup: CleanupConfig,
                    on_person: Callable[[int, int], None] | None = None) -> numpy.ndarray:
    photo_shape = cleared.shape
    sequence = _painting_sequence(tasks, disparity, output_dir, depth)
    nearest_first = depth.paint_order == "nearest_first"
    if depth.save_debug and sequence:
        write_order(output_dir, tasks[0].photo_stem, depth.paint_order,
                    {task.person_index: mask for task, mask in sequence})
    union = numpy.zeros(photo_shape[:2], dtype=bool)
    protected = numpy.zeros_like(union)
    canvas = cleared
    for rank, (task, original) in enumerate(sequence):
        if on_person is not None:
            on_person(rank + 1, len(sequence))
        union |= original > 0
        mask = original & ~protected
        head = found_head(task.box, task.head, depth)
        include = mask if depth.headgear_for(task.slug) else None
        window = inpaint_window(task.box, canvas.shape, depth.context_ratio, depth.render_pixels, include)
        region = window.region
        if nearest_first and not mask[region.top:region.bottom, region.left:region.right].any():
            LOGGER.info("empty mask skipped: photo=%s person=%s", task.photo_stem, task.person_index)
            if depth.save_debug:
                write_protection(output_dir, task, rank, head, original, mask, protected)
            continue
        control = control_image(softened_within(disparity, head_region(task.box, task.head, photo_shape, depth)),
                                window)
        painter.use(task.slug)
        LOGGER.info("painting with depth: photo=%s person=%d slug=%s window=%dx%d", task.photo_stem,
                    task.person_index, task.slug, window.render_width, window.render_height)
        painted, locks = _painted_window(painter, task, encoded, canvas, mask, window, control, rendering,
                                         depth, protected)
        matte = remover.cut_out(painted)[:, :, 3]
        selection = matte_selection(mask, matte, window, depth.min_matte_coverage)
        if selection.fallback:
            LOGGER.warning("matte fallback: photo=%s person=%s coverage=%s", task.photo_stem,
                           task.person_index, selection.coverage)
        alpha = paste_alpha(selection.kept, window, depth.feather_pixels, protected)
        result = blended_back(canvas, painted, window, alpha)
        changed = int(numpy.count_nonzero(numpy.any(canvas[protected] != result[protected], axis=1)))
        if depth.save_debug:
            write_depict_debug(output_dir, task, rank, window, painted, matte, mask, selection.kept)
            write_protection(output_dir, task, rank, head, original, mask, protected, locks, alpha, selection, changed)
        if changed:
            raise RuntimeError(f"{task.photo_stem} p{task.person_index} changed {changed} protected pixels")
        if nearest_first:
            protected |= selection.foreground
        canvas = result
        torch.cuda.empty_cache()
    if not cleanup.during_depict:
        return canvas
    return cleaned(canvas, cleared, union, cleanup, depth.feather_pixels)


def depict_stage(input_dir: Path, output_dir: Path, weights_dir: Path, loras: CharacterLoraConfig,
                 rendering: RenderingConfig, depth: DepthPaintingConfig, cleanup: CleanupConfig,
                 warm: WarmModels | None = None, on_person: Callable[[int, int], None] | None = None) -> int:
    tasks = read_plan(output_dir / PLAN_FILE_NAME)
    encoded: dict[str, EncodedPrompt] = torch.load(output_dir / PROMPTS_FILE_NAME, weights_only=False)
    ensure_directory(output_dir / DEPICTED_DIR_NAME)
    photos = {path.stem: path for path in _photo_paths(input_dir)}
    tasks_by_photo: dict[str, list[PaintingTask]] = {}
    for task in tasks:
        tasks_by_photo.setdefault(task.photo_stem, []).append(task)
    _clear_people(photos, tasks_by_photo, output_dir, weights_dir, rendering, depth, warm.inpainter if warm else None)
    painter = warm.painter if warm else None
    remover = warm.remover if warm else None
    finished = 0
    for photo_stem, photo_tasks in tasks_by_photo.items():
        if depicted_path(output_dir, photo_stem).is_file():
            LOGGER.info("depicted photo reused: photo=%s", photo_stem)
            continue
        cleared = cv2.imread(str(cleared_path(output_dir, photo_stem)))
        if cleared is None:
            LOGGER.warning("input photo missing: photo=%s dir=%s", photo_stem, input_dir)
            continue
        disparity = _disparity(output_dir, photo_stem, cleared.shape[:2])
        if disparity is None:
            LOGGER.warning("depth missing, run 'transform encode' first: photo=%s", photo_stem)
            continue
        if painter is None:
            painter = QwenDepthPainter(rendering, depth, loras.restricted_to(
                    frozenset(task.slug for task in tasks)).characters)
            remover = BackgroundRemover(depth.matte_model, depth.matte_on_cpu)
        depicted = _depicted_photo(painter, remover, cleared, disparity, tuple(photo_tasks), encoded, output_dir,
                                   rendering, depth, cleanup, on_person)
        cv2.imwrite(str(depicted_path(output_dir, photo_stem)), depicted)
        finished += 1
        LOGGER.info("depicted photo finished: photo=%s people=%d", photo_stem, len(photo_tasks))
    return finished


def _edit_inputs(photos: dict[str, Path], output_dir: Path,
                 photo_stem: str) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray] | None:
    photo = cv2.imread(str(photos[photo_stem])) if photo_stem in photos else None
    cleared = cv2.imread(str(cleared_path(output_dir, photo_stem)))
    if photo is None or cleared is None:
        LOGGER.warning("input photo missing: photo=%s", photo_stem)
        return None
    disparity = _disparity(output_dir, photo_stem, photo.shape[:2])
    if disparity is None:
        LOGGER.warning("depth missing, run 'transform encode' first: photo=%s", photo_stem)
        return None
    return photo, cleared, disparity


def edit_stage(input_dir: Path, output_dir: Path, weights_dir: Path, loras: CharacterLoraConfig,
               rendering: RenderingConfig, depth: DepthPaintingConfig, edit: EditPaintingConfig,
               cleanup: CleanupConfig) -> int:
    tasks = read_plan(output_dir / PLAN_FILE_NAME)
    slugs = frozenset(task.slug for task in tasks)
    characters = loras.restricted_to(slugs)
    missing = slugs - characters.by_slug().keys()
    if missing:
        raise ValueError(f"characters missing from transform.characters: {sorted(missing)}")
    references = {slug: reference_image(reference_path(slug, edit)) for slug in sorted(slugs)}
    ensure_directory(output_dir / DEPICTED_DIR_NAME)
    photos = {path.stem: path for path in _photo_paths(input_dir)}
    tasks_by_photo: dict[str, list[PaintingTask]] = {}
    for task in tasks:
        tasks_by_photo.setdefault(task.photo_stem, []).append(task)
    _clear_people(photos, tasks_by_photo, output_dir, weights_dir, rendering, depth)
    painter = None
    remover = None
    finished = 0
    for photo_stem, photo_tasks in tasks_by_photo.items():
        if depicted_path(output_dir, photo_stem).is_file():
            LOGGER.info("edited photo reused: photo=%s", photo_stem)
            continue
        inputs = _edit_inputs(photos, output_dir, photo_stem)
        if inputs is None:
            continue
        photo, cleared, disparity = inputs
        if painter is None:
            painter = QwenEditPainter(rendering, edit, characters.characters)
            remover = BackgroundRemover(depth.matte_model, depth.matte_on_cpu)
        sequence = _painting_sequence(tuple(photo_tasks), disparity, output_dir, depth)
        canvas = cleared if edit.use_cleared_input else photo
        edited = edited_photo(painter, remover, canvas, sequence, references, characters.by_slug(), edit,
                              depth.feather_pixels, rendering.seed)
        cv2.imwrite(str(depicted_path(output_dir, photo_stem)),
                    finished_photo(edited, cleared, cleanup, depth.feather_pixels))
        finished += 1
        LOGGER.info("edited photo finished: photo=%s people=%d", photo_stem, len(photo_tasks))
    return finished

