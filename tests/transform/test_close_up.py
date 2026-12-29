from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import numpy
import torch

from sharedkernel.config_provider import ConfigProvider
from sharedkernel.utils.geometry import BoundingBox
from transform.close_up import CloseUpZoom
from transform.depth_painting import DEPTH_NEGATIVE_PROMPT, paint_mask
from transform.painting_plan import PaintingTask
from transform.scene_inpainting import inpaint_window, pasted_back, window_image, window_mask
from transform.transform_config import CleanupConfig, DepthPaintingConfig, RenderingConfig

with patch.dict(sys.modules, {name: MagicMock() for name in (
        "rembg", "diffusers", "diffusers.pipelines.qwenimage.pipeline_qwenimage_controlnet",
        "transform.head_locator", "transform.person_detector")}):
    import transform.staged_transform as staged

_PROVIDER = ConfigProvider.from_file(Path("config/config.toml"))
_DEPTH = replace(DepthPaintingConfig.from_config_provider(_PROVIDER), render_pixels=256, feather_pixels=1, save_debug=False)
_RENDERING = RenderingConfig.from_config_provider(_PROVIDER)
_TASK = PaintingTask("photo", 2, "slug", BoundingBox(0, 0, 100, 100), "", "", "person", BoundingBox(30, 0, 70, 30))
_CANVAS = numpy.full((100, 100, 3), 24, numpy.uint8)
_WINDOW = inpaint_window(_TASK.box, _CANVAS.shape, _DEPTH.context_ratio, _DEPTH.render_pixels)


class TestCloseUpZoom(unittest.TestCase):
    def test_scaled_head_occupies_target_fraction_of_rendered_height(self) -> None:
        zoom = CloseUpZoom.for_head(_WINDOW, 30, 0.15)
        head = numpy.zeros((100, 100), numpy.uint8)
        head[:30, 30:70] = 1
        self.assertAlmostEqual(0.15, zoom.mask(head)[:, 128].mean(), delta=1 / 256)

    def test_only_real_photo_pixels_are_paintable_at_all_four_edges(self) -> None:
        zoom = CloseUpZoom.for_head(_WINDOW, 30, 0.15)
        expected = numpy.zeros((256, 256), numpy.uint8)
        expected[64:192, 64:192] = 1
        numpy.testing.assert_array_equal(expected, zoom.mask(numpy.ones((100, 100), bool)))
        scene = zoom.scene(_CANVAS)
        self.assertTrue((scene[:60] == 128).all())
        self.assertTrue((scene[70:180, 70:180] == 24).all())

    def test_wide_view_uses_photo_context_beyond_the_normal_window(self) -> None:
        canvas = numpy.full((200, 300, 3), 54, numpy.uint8)
        window = inpaint_window(BoundingBox(100, 50, 200, 150), canvas.shape, 0, 256)
        zoom = CloseUpZoom.for_head(window, 30, 0.15)
        self.assertTrue((zoom.scene(canvas)[10, 10] == 54).all())

    def test_invalid_settings_fail_at_construction(self) -> None:
        with self.assertRaisesRegex(ValueError, "target_head_ratio"):
            replace(_DEPTH, target_head_ratio=0)
        with self.assertRaisesRegex(ValueError, "refine_strength"):
            replace(_DEPTH, refine_strength=1.1)


class TestTwoPassPainting(unittest.TestCase):
    def setUp(self) -> None:
        self.painter = Mock()
        self.remover = Mock()
        self.remover.cut_out.return_value = numpy.full((256, 256, 4), 255, numpy.uint8)
        self.silhouette = numpy.zeros((100, 100), bool)
        self.silhouette[:, 20:80] = True
        self.mask = paint_mask(self.silhouette, _TASK.box, _TASK.head, _DEPTH)
        self.first = numpy.full((256, 256, 3), 81, numpy.uint8)
        self.first[:, :64] = 210
        self.encoded = {"person": Mock(), DEPTH_NEGATIVE_PROMPT: Mock()}

    def _depict(self, depth: DepthPaintingConfig, task: PaintingTask = _TASK) -> numpy.ndarray:
        with patch.object(staged, "_silhouette", return_value=self.silhouette):
            return staged._depicted_photo(self.painter, self.remover, _CANVAS, numpy.zeros((100, 100)),
                                          (task,), self.encoded, Path("."), _RENDERING, depth,
                                          CleanupConfig.from_config_provider(_PROVIDER))

    def test_probe_can_defer_cleanup_until_after_download(self) -> None:
        self.painter.paint.return_value = self.first
        with patch.dict("os.environ", {"BOMBIFIKATOR_TRANSFORM_CLEANUP_DURING_DEPICT": "false"}), \
                patch.object(staged, "cleaned") as cleanup:
            self._depict(_DEPTH)
            cleanup.assert_not_called()

    def test_default_preserves_single_call_and_paste(self) -> None:
        self.painter.paint.return_value = self.first
        result = self._depict(_DEPTH)
        self.painter.paint.assert_called_once()
        args, kwargs = self.painter.paint.call_args
        self.assertEqual({}, kwargs)
        self.assertEqual((self.encoded["person"], self.encoded[DEPTH_NEGATIVE_PROMPT]), args[:2])
        numpy.testing.assert_array_equal(window_image(_CANVAS, _WINDOW), args[2])
        numpy.testing.assert_array_equal(window_mask(self.mask, _WINDOW), args[3])
        numpy.testing.assert_array_equal(numpy.zeros_like(self.first), args[4])
        self.assertEqual((0.0, _RENDERING.seed + 2), args[5:])
        numpy.testing.assert_array_equal(pasted_back(_CANVAS, self.first, self.mask, _WINDOW, 1), result)

    def test_small_head_still_gets_one_normal_depth_pass(self) -> None:
        self.painter.paint.return_value = self.first
        self._depict(replace(_DEPTH, two_pass_close_up=True), replace(_TASK, head=BoundingBox(30, 0, 70, 10)))
        self.painter.paint.assert_called_once()
        args = self.painter.paint.call_args.args
        self.assertEqual(_DEPTH.conditioning_scale, args[5])
        numpy.testing.assert_array_equal(window_image(_CANVAS, _WINDOW), args[2])

    def test_close_up_without_head_uses_configured_estimate(self) -> None:
        self.painter.paint.return_value = self.first
        depth = replace(_DEPTH, two_pass_close_up=True, target_head_ratio=0.1, missing_head_ratio=0.2)
        self._depict(depth, replace(_TASK, head=None))
        first, second = self.painter.paint.call_args_list
        self.assertEqual(128, numpy.count_nonzero(first.args[3][:, 128]))
        self.assertEqual(0.0, second.args[5])

    def test_refinement_uses_enlarged_person_and_normal_mask_before_matte(self) -> None:
        refined = numpy.full_like(self.first, 150)
        self.painter.paint.side_effect = [self.first, refined]
        self.remover.cut_out.return_value[:, :110, 3] = 0
        result = self._depict(replace(_DEPTH, two_pass_close_up=True, refine_strength=0.4))
        first, second = self.painter.paint.call_args_list
        self.assertFalse(first.args[3][:64].any())
        self.assertEqual({"strength": 0.4}, second.kwargs)
        area = window_mask(self.mask, _WINDOW)
        numpy.testing.assert_array_equal(area, second.args[3])
        self.assertTrue((second.args[2][area > 0] == 81).all())
        self.assertTrue((second.args[2][area == 0] == 24).all())
        self.remover.cut_out.assert_called_once_with(refined)
        self.assertEqual(24, result[50, 30, 0])
        self.assertEqual(150, result[50, 60, 0])

    def test_zero_strength_pastes_enlarged_first_pass_without_refinement(self) -> None:
        self.first[:, 150:] = 115
        self.painter.paint.return_value = self.first
        result = self._depict(replace(_DEPTH, two_pass_close_up=True, refine_strength=0))
        self.painter.paint.assert_called_once()
        self.assertEqual(81, result[50, 62, 0])
        self.assertEqual(115, result[50, 73, 0])
        self.assertEqual(24, result[50, 0, 0])

    def test_refinement_starts_from_latents_noised_at_first_remaining_timestep(self) -> None:
        painter = object.__new__(staged.QwenDepthPainter)
        painter._config = replace(_RENDERING, inference_steps=40)
        painter._depth = _DEPTH
        painter._device = "cpu"
        painter._pipeline = Mock()
        scheduler = painter._pipeline.scheduler
        scheduler.timesteps = torch.tensor([520, 480])
        original = torch.ones((1, 256, 64))
        painter._packed_latents = Mock(return_value=original)
        painter._pipeline.return_value.images = [MagicMock()]
        painter._pipeline.return_value.images[0].convert.return_value = self.first
        painter.paint(Mock(), Mock(), self.first, numpy.ones((256, 256)), self.first, 0.0, 42, strength=0.35)
        inputs = painter._pipeline.call_args.kwargs
        self.assertEqual(14, len(inputs["sigmas"]))
        self.assertAlmostEqual(0.35, inputs["sigmas"][0])
        self.assertEqual(inputs["sigmas"], scheduler.set_timesteps.call_args.kwargs["sigmas"])
        self.assertIs(original, scheduler.scale_noise.call_args.args[0])
        self.assertEqual([520], scheduler.scale_noise.call_args.args[1].tolist())
        self.assertIs(scheduler.scale_noise.return_value, inputs["latents"])


if __name__ == "__main__":
    unittest.main()
