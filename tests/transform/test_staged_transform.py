from __future__ import annotations

import hashlib
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy

from sharedkernel.config_provider import ConfigProvider
from sharedkernel.utils.geometry import BoundingBox
from transform.depth_painting import DEPTH_NEGATIVE_PROMPT
from transform.painting_plan import PaintingTask
from transform.transform_config import (CharacterLoraConfig, CleanupConfig, DepthPaintingConfig, EditPaintingConfig,
                                        RenderingConfig, TrainedCharacter)

with patch.dict(sys.modules, {name: MagicMock() for name in (
        "rembg", "diffusers", "diffusers.pipelines.qwenimage.pipeline_qwenimage_controlnet",
        "transform.head_locator", "transform.person_detector")}):
    import transform.staged_transform as staged


class TestDepictStage(unittest.TestCase):
    def _depict(self, root: Path, depth: DepthPaintingConfig) -> bytes:
        provider = ConfigProvider.from_file(Path("config/config.toml"))
        rendering = RenderingConfig.from_config_provider(provider)
        cleanup = replace(CleanupConfig.from_config_provider(provider), during_depict=False)
        near = PaintingTask("group", 1, "near", BoundingBox(50, 0, 100, 100), "", "", "person")
        far = replace(near, person_index=3, slug="far", box=BoundingBox(0, 0, 50, 100))
        disparity = numpy.zeros((100, 100), numpy.float32)
        disparity[:, 50:] = 1
        cleared = staged.cleared_path(root, "group")
        cleared.parent.mkdir(parents=True)
        cv2.imwrite(str(cleared), numpy.zeros((100, 100, 3), numpy.uint8))
        for task in (near, far):
            path = staged.mask_path(root, "group", task.person_index)
            path.parent.mkdir(exist_ok=True)
            mask = numpy.zeros_like(disparity, numpy.uint8)
            mask[:, task.box.left:task.box.right] = 255
            cv2.imwrite(str(path), mask)

        painter = Mock()
        painter.paint.side_effect = [numpy.full((256, 256, 3), color, numpy.uint8) for color in (80, 210)]
        remover = Mock()
        remover.cut_out.return_value = numpy.full((256, 256, 4), 255, numpy.uint8)
        remover.cut_out.return_value[:64, :, 3] = 0
        encoded = {"person": Mock(), DEPTH_NEGATIVE_PROMPT: Mock()}
        with (
            patch.object(staged, "read_plan", return_value=(near, far)),
            patch.object(staged.torch, "load", return_value=encoded),
            patch.object(staged, "_disparity", return_value=disparity),
            patch.object(staged, "QwenDepthPainter", return_value=painter),
            patch.object(staged, "BackgroundRemover", return_value=remover),
        ):
            self.assertEqual(1, staged.depict_stage(root, root, root, Mock(), rendering, depth, cleanup))
        self.assertEqual(2, painter.paint.call_count)
        self.assertEqual(2, remover.cut_out.call_count)
        result = staged.depicted_path(root, "group")
        photo = cv2.imread(str(result))
        self.assertEqual([0, 80, 210], photo[[5, 50, 50], [25, 25, 75], 0].tolist())
        return result.read_bytes()

    def test_saving_each_person_in_painting_order_leaves_the_depicted_png_unchanged(self) -> None:
        provider = ConfigProvider.from_file(Path("config/config.toml"))
        depth = replace(DepthPaintingConfig.from_config_provider(provider), render_pixels=256)
        with patch.dict("os.environ", {"BOMBIFIKATOR_TRANSFORM_DEPTH_PAINTING_SAVE_DEBUG": "false"}):
            disabled = replace(DepthPaintingConfig.from_config_provider(provider), render_pixels=256)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = self._depict(root / "off", disabled)
            self.assertEqual("34c79e2494db53c6dbaab5d599d0ed1325c3458676ebaf2fbd387d916262f849",
                             hashlib.sha256(baseline).hexdigest())
            self.assertFalse((root / "off" / "depict_debug").exists())
            self.assertEqual(baseline, self._depict(root / "on", depth))
            folder = root / "on" / "depict_debug" / "group"
            expected = {prefix + suffix for prefix in ("r00_p3", "r01_p1")
                        for suffix in ("_window.png", "_matte.png", "_mask.png", "_kept.png", ".toml")}
            self.assertTrue(expected.issubset({path.name for path in folder.iterdir()}))


class TestPaintingStage(unittest.TestCase):
    def _configs(self, enabled: bool) -> tuple[RenderingConfig, DepthPaintingConfig, EditPaintingConfig,
                                               CleanupConfig]:
        provider = ConfigProvider.from_file(Path("config/config.toml"))
        edit = replace(EditPaintingConfig.from_config_provider(provider), enabled=enabled, render_pixels=256)
        return (RenderingConfig.from_config_provider(provider),
                replace(DepthPaintingConfig.from_config_provider(provider), save_debug=False),
                edit, replace(CleanupConfig.from_config_provider(provider), during_depict=False))

    def test_switch_off_runs_the_depth_painting_and_never_the_edit(self) -> None:
        rendering, depth, edit, cleanup = self._configs(enabled=False)
        root, loras = Path("unused"), Mock()
        with (
            patch.object(staged, "depict_stage", return_value=3) as depict,
            patch.object(staged, "edit_stage") as edited,
        ):
            self.assertEqual(3, staged.painting_stage(root, root, root, loras, rendering, depth, edit, cleanup))
        depict.assert_called_once_with(root, root, root, loras, rendering, depth, cleanup)
        edited.assert_not_called()

    def test_switch_on_edits_the_original_photo_with_each_matched_reference(self) -> None:
        rendering, depth, edit, cleanup = self._configs(enabled=True)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cv2.imwrite(str(root / "group.png"), numpy.full((100, 100, 3), 120, numpy.uint8))
            reference = root / "hero.png"
            cv2.imwrite(str(reference), numpy.full((8, 8, 3), 7, numpy.uint8))
            edit = replace(edit, references={"hero": reference})
            cleared = staged.cleared_path(root, "group")
            cleared.parent.mkdir(parents=True)
            cv2.imwrite(str(cleared), numpy.zeros((100, 100, 3), numpy.uint8))
            task = PaintingTask("group", 0, "hero", BoundingBox(20, 10, 80, 90), "", "", "person")
            mask = numpy.zeros((100, 100), numpy.uint8)
            mask[30:80, 30:70] = 255
            staged.mask_path(root, "group", 0).parent.mkdir(exist_ok=True)
            cv2.imwrite(str(staged.mask_path(root, "group", 0)), mask)
            loras = CharacterLoraConfig(characters=(TrainedCharacter("hero", "tok", Path("x"), "hero look"),))
            painter = Mock()
            painter.paint.side_effect = lambda request: numpy.full_like(request.scene, 250)
            remover = Mock()
            remover.cut_out.side_effect = lambda image: numpy.dstack(
                    [image, numpy.zeros(image.shape[:2], numpy.uint8)])
            with (
                patch.object(staged, "read_plan", return_value=(task,)),
                patch.object(staged, "_disparity", return_value=numpy.zeros((100, 100), numpy.float32)),
                patch.object(staged, "QwenEditPainter", return_value=painter) as painter_class,
                patch.object(staged, "BackgroundRemover", return_value=remover),
                patch.object(staged, "QwenDepthPainter") as depth_painter,
            ):
                self.assertEqual(1, staged.painting_stage(root, root, root, loras, rendering, depth, edit, cleanup))
            depth_painter.assert_not_called()
            painter_class.assert_called_once_with(rendering, edit, loras.characters)
            request = painter.paint.call_args.args[0]
            self.assertTrue((request.scene == 120).all())
            self.assertTrue((request.references[0] == 7).all())
            self.assertIn("hero look", request.instruction)
            result = cv2.imread(str(staged.depicted_path(root, "group")))
            self.assertEqual([120, 250], result[[5, 55], [5, 50], 0].tolist())

    def test_character_without_lora_entry_is_rejected_before_painting(self) -> None:
        rendering, depth, edit, cleanup = self._configs(enabled=True)
        task = PaintingTask("group", 0, "stranger", BoundingBox(0, 0, 10, 10), "", "", "")
        root = Path("unused")
        with patch.object(staged, "read_plan", return_value=(task,)):
            with self.assertRaisesRegex(ValueError, "stranger"):
                staged.edit_stage(root, root, root, CharacterLoraConfig(characters=()), rendering, depth, edit,
                                  cleanup)


if __name__ == "__main__":
    unittest.main()
