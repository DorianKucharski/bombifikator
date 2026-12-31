from __future__ import annotations

import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy
import tomli_w

from sharedkernel.config_provider import ConfigProvider
from sharedkernel.utils.geometry import BoundingBox
from transform.edit_painting import (EditedPhoto, EditRequest, edit_instruction, edit_selection, edited_photo,
                                     finished_photo, reference_image, reference_path)
from transform.painting_plan import PaintingTask
from transform.transform_config import CleanupConfig, EditPaintingConfig, TrainedCharacter, edit_painting_enabled

_PAINTED = (0, 0, 255)


class _FakePainter:
    def __init__(self) -> None:
        self.calls: list[tuple[str, EditRequest]] = []
        self._active = ""

    def use(self, slug: str) -> None:
        self._active = slug

    def paint(self, request: EditRequest) -> numpy.ndarray:
        self.calls.append((self._active, request))
        return numpy.full_like(request.scene, _PAINTED)


class _FakeMatting:
    def __init__(self, opaque: bool) -> None:
        self._opaque = opaque

    def cut_out(self, image: numpy.ndarray) -> numpy.ndarray:
        alpha = numpy.full(image.shape[:2], 255 if self._opaque else 0, numpy.uint8)
        return numpy.dstack([image, alpha])


def _config(**changes: object) -> EditPaintingConfig:
    config = EditPaintingConfig.from_config_provider(ConfigProvider.from_file(Path("config/config.toml")))
    return replace(config, render_pixels=256, context_ratio=0.0, area_growth_ratio=0.0, **changes)


def _character(slug: str) -> TrainedCharacter:
    return TrainedCharacter(slug=slug, token=f"{slug}_token", lora_path=Path("unused.safetensors"),
                            appearance=f"{slug} look")


class TestEditPaintingConfig(unittest.TestCase):
    def test_edit_painting_is_off_in_the_committed_config(self) -> None:
        self.assertFalse(edit_painting_enabled(ConfigProvider.from_file(Path("config/config.toml"))))

    def test_config_without_the_section_keeps_editing_off_and_only_its_settings_fail(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.toml"
            path.write_text("[transform]\noutput_dir = \"out\"\n")
            provider = ConfigProvider.from_file(path)
            self.assertFalse(edit_painting_enabled(provider))
            with self.assertRaisesRegex(ValueError, "transform.edit_painting.model_id"):
                EditPaintingConfig.from_config_provider(provider)

    def test_environment_switch_turns_editing_on(self) -> None:
        with patch.dict(os.environ, {"BOMBIFIKATOR_TRANSFORM_EDIT_PAINTING_ENABLED": "true"}):
            self.assertTrue(edit_painting_enabled(ConfigProvider.from_file(Path("config/config.toml"))))

    def test_instruction_without_subject_placeholder_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _config(instruction="replace the person")


class TestReferenceChoice(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        cards = self.root / "cards" / "hero"
        cards.mkdir(parents=True)
        for name in ("00.png", "01.png"):
            cv2.imwrite(str(cards / name), numpy.zeros((4, 4, 3), numpy.uint8))
        with (cards / "manifest.toml").open("wb") as handle:
            tomli_w.dump({"references": [{"file_name": "01.png"}, {"file_name": "00.png"}]}, handle)
        self.chosen = self.root / "chosen.png"
        cv2.imwrite(str(self.chosen), numpy.zeros((4, 4, 3), numpy.uint8))

    def test_configured_reference_wins_over_cards(self) -> None:
        config = _config(references_dir=self.root / "cards", references={"hero": self.chosen})
        self.assertEqual(self.chosen, reference_path("hero", config))

    def test_first_card_in_manifest_order_is_used_without_configured_reference(self) -> None:
        config = _config(references_dir=self.root / "cards", references={})
        self.assertEqual(self.root / "cards" / "hero" / "01.png", reference_path("hero", config))

    def test_missing_reference_names_the_character(self) -> None:
        config = _config(references_dir=self.root / "cards", references={})
        with self.assertRaisesRegex(ValueError, "villain"):
            reference_path("villain", config)

    def test_configured_reference_that_does_not_exist_is_rejected(self) -> None:
        config = _config(references_dir=self.root / "cards", references={"hero": self.root / "gone.png"})
        with self.assertRaisesRegex(ValueError, "gone.png"):
            reference_path("hero", config)

    def test_transparent_reference_is_flattened_on_white(self) -> None:
        path = self.root / "transparent.png"
        cv2.imwrite(str(path), numpy.zeros((4, 4, 4), numpy.uint8))
        self.assertTrue((reference_image(path) == 255).all())


class TestEditInstruction(unittest.TestCase):
    def test_instruction_names_appearance_without_loras(self) -> None:
        instruction = edit_instruction(_config(use_character_loras=False), _character("hero"))
        self.assertIn("hero look", instruction)
        self.assertNotIn("hero_token", instruction)

    def test_instruction_starts_subject_with_token_when_loras_are_used(self) -> None:
        instruction = edit_instruction(_config(use_character_loras=True), _character("hero"))
        self.assertIn("hero_token, hero look", instruction)


class TestEditSelection(unittest.TestCase):
    def test_matte_attached_to_the_mask_extends_the_paste_inside_the_area(self) -> None:
        mask = numpy.zeros((10, 10), numpy.uint8)
        mask[4:8, 4:8] = 1
        foreground = numpy.zeros((10, 10), bool)
        foreground[2:8, 4:8] = True
        foreground[0, 0] = True
        area = numpy.zeros((10, 10), numpy.uint8)
        area[3:9, 3:9] = 1
        kept = edit_selection(mask, foreground, area)
        self.assertTrue(kept[3, 5])
        self.assertFalse(kept[2, 5])
        self.assertFalse(kept[0, 0])
        self.assertTrue(kept[mask > 0].all())

    def test_empty_matte_keeps_exactly_the_mask(self) -> None:
        mask = numpy.zeros((10, 10), numpy.uint8)
        mask[2:5, 2:5] = 1
        kept = edit_selection(mask, numpy.zeros((10, 10), bool), numpy.ones((10, 10), numpy.uint8))
        numpy.testing.assert_array_equal(mask > 0, kept)


class TestEditedPhoto(unittest.TestCase):
    def setUp(self) -> None:
        self.photo = numpy.full((100, 200, 3), 90, numpy.uint8)
        self.far = PaintingTask("group", 3, "far", BoundingBox(10, 10, 60, 90), "", "", "")
        self.near = PaintingTask("group", 1, "near", BoundingBox(110, 10, 160, 90), "", "", "")
        self.masks = {}
        for task in (self.far, self.near):
            mask = numpy.zeros((100, 200), numpy.uint8)
            mask[task.box.top + 20:task.box.bottom - 20, task.box.left + 10:task.box.right - 10] = 1
            self.masks[task.person_index] = mask
        self.references = {"far": numpy.full((8, 8, 3), 1, numpy.uint8),
                           "near": numpy.full((8, 8, 3), 2, numpy.uint8)}
        self.characters = {"far": _character("far"), "near": _character("near")}

    def _edit(self, painter: _FakePainter, opaque: bool = False, growth: float = 0.0) -> EditedPhoto:
        sequence = tuple((task, self.masks[task.person_index]) for task in (self.far, self.near))
        config = replace(_config(), area_growth_ratio=growth)
        return edited_photo(painter, _FakeMatting(opaque), self.photo, sequence, self.references, self.characters,
                            config, 1, 42)

    def test_each_person_is_sent_in_order_with_its_reference_seed_and_window(self) -> None:
        painter = _FakePainter()
        self._edit(painter)
        self.assertEqual(["far", "near"], [slug for slug, _ in painter.calls])
        far_request, near_request = (request for _, request in painter.calls)
        self.assertIs(self.references["far"], far_request.references[0])
        self.assertIs(self.references["near"], near_request.references[0])
        self.assertEqual((45, 43), (far_request.seed, near_request.seed))
        self.assertIn("far look", far_request.instruction)
        self.assertEqual(far_request.scene.shape[:2], far_request.area.shape)
        self.assertTrue(far_request.area.any())

    def test_first_person_sees_the_untouched_photo_and_later_people_see_earlier_edits(self) -> None:
        painter = _FakePainter()
        self._edit(painter)
        far_request, near_request = (request for _, request in painter.calls)
        self.assertTrue((far_request.scene == 90).all())
        self.assertEqual(far_request.scene.shape, near_request.scene.shape)

    def test_edit_lands_inside_the_masks_and_leaves_the_rest_of_the_photo(self) -> None:
        edited = self._edit(_FakePainter())
        union = (self.masks[3] > 0) | (self.masks[1] > 0)
        numpy.testing.assert_array_equal(union, edited.painted_area)
        self.assertTrue((edited.canvas[50, 35] == _PAINTED).all())
        self.assertTrue((edited.canvas[50, 135] == _PAINTED).all())
        self.assertTrue((edited.canvas[5, 5] == 90).all())
        self.assertTrue((edited.canvas[50, 100] == 90).all())

    def test_matte_spreads_the_paste_over_the_grown_area_but_not_past_the_window(self) -> None:
        edited = self._edit(_FakePainter(), opaque=True, growth=0.5)
        self.assertTrue(edited.painted_area[15:85, 12:58].all())
        self.assertFalse(edited.painted_area[:, 60:110].any())

    def test_wrong_painted_size_is_rejected(self) -> None:
        class _Shrinking(_FakePainter):
            def paint(self, request: EditRequest) -> numpy.ndarray:
                return request.scene[:-16]

        with self.assertRaisesRegex(ValueError, "p3"):
            self._edit(_Shrinking())

    def test_photo_is_not_mutated(self) -> None:
        before = self.photo.copy()
        self._edit(_FakePainter())
        numpy.testing.assert_array_equal(before, self.photo)


class TestFinishedPhoto(unittest.TestCase):
    def test_cleanup_off_returns_the_edited_canvas(self) -> None:
        provider = ConfigProvider.from_file(Path("config/config.toml"))
        cleanup = replace(CleanupConfig.from_config_provider(provider), during_depict=False)
        canvas = numpy.full((20, 20, 3), 7, numpy.uint8)
        edited = EditedPhoto(canvas=canvas, painted_area=numpy.ones((20, 20), bool))
        self.assertIs(canvas, finished_photo(edited, numpy.zeros_like(canvas), cleanup, 3))


if __name__ == "__main__":
    unittest.main()
