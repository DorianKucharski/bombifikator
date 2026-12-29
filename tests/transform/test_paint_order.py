from __future__ import annotations

import sys
import tomllib
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy
import torch

from sharedkernel.config_provider import ConfigProvider
from sharedkernel.utils.geometry import BoundingBox
from transform.depth_painting import DEPTH_NEGATIVE_PROMPT
from transform.latent_lock import LatentLock
from transform.painting_plan import PaintingTask
from transform.scene_inpainting import InpaintWindow, paste_alpha, window_mask
from transform.transform_config import CleanupConfig, DepthPaintingConfig, RenderingConfig

with patch.dict(sys.modules, {name: MagicMock() for name in (
        "rembg", "diffusers", "diffusers.pipelines.qwenimage.pipeline_qwenimage_controlnet",
        "transform.head_locator", "transform.person_detector")}):
    import transform.staged_transform as staged

_PROVIDER = ConfigProvider.from_file(Path("config/config.toml"))
_RENDERING = RenderingConfig.from_config_provider(_PROVIDER)
_DEPTH = replace(DepthPaintingConfig.from_config_provider(_PROVIDER), render_pixels=256, paint_order="nearest_first")
_BOX = BoundingBox(0, 0, 256, 256)


class TestProtection(unittest.TestCase):
    def test_unknown_paint_order_is_rejected_by_the_provider_constructor(self) -> None:
        with patch.dict("os.environ", {"BOMBIFIKATOR_TRANSFORM_DEPTH_PAINTING_PAINT_ORDER": "unknown"}):
            with self.assertRaisesRegex(ValueError, "paint_order"):
                DepthPaintingConfig.from_config_provider(_PROVIDER)

    def test_a_single_protected_pixel_locks_a_mixed_patch_even_when_the_resize_drops_it(self) -> None:
        window = InpaintWindow(BoundingBox(10, 10, 522, 522), 256, 256)
        protected = numpy.zeros((530, 530), bool)
        protected[11, 43] = True
        self.assertFalse(window_mask(protected, window).any())
        area = window_mask(~protected, window)
        lock = LatentLock.projected(protected, window, area)
        self.assertEqual([[0, 1]], numpy.argwhere(lock.mixed).tolist())
        actual = staged.QwenDepthPainter._latent_mask(area, torch.zeros(1), lock.locked)
        self.assertEqual([1, 0, 1], actual.flatten()[:3].tolist())

    def test_feather_cannot_cross_the_protected_boundary(self) -> None:
        protected = numpy.zeros((256, 256), bool)
        protected[:, :128] = True
        window = InpaintWindow(_BOX, 256, 256)
        self.assertTrue(paste_alpha(~protected, window, 15)[protected].any())
        self.assertFalse(paste_alpha(~protected, window, 15, protected)[protected].any())


class TestNearestFirst(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.folder = self.root / "depict_debug" / "group"
        self.painter = Mock()
        self.painter.paint.side_effect = [numpy.full((256, 256, 3), color, numpy.uint8) for color in (80, 150, 210)]
        self.remover = Mock()
        self.full = numpy.full((256, 256, 4), 255, numpy.uint8)
        self.remover.cut_out.return_value = self.full
        self.columns = numpy.indices((256, 256))[1]
        self.disparity = numpy.zeros((256, 256))
        self.far = self.columns < 90
        self.middle = (self.columns >= 90) & (self.columns < 170)
        self.near = self.columns >= 170

    def _depict(self, *silhouettes: numpy.ndarray, depth: DepthPaintingConfig = _DEPTH) -> numpy.ndarray:
        tasks = tuple(PaintingTask("group", index, str(index), _BOX, "", "", "person")
                      for index in (7, 2, 4)[:len(silhouettes)])
        cleanup = replace(CleanupConfig.from_config_provider(_PROVIDER), during_depict=False)
        with patch.object(staged, "_silhouette", side_effect=silhouettes):
            return staged._depicted_photo(self.painter, self.remover, numpy.zeros((256, 256, 3), numpy.uint8),
                                          self.disparity, tasks, {"person": Mock(), DEPTH_NEGATIVE_PROMPT: Mock()},
                                          self.root, _RENDERING, depth, cleanup)

    def test_three_tied_people_keep_ownership_and_seeds_and_protect_both_earlier_people(self) -> None:
        result = self._depict(self.far | self.near, self.middle | self.near, self.near)
        calls = self.painter.paint.call_args_list
        self.assertEqual([4, 2, 7], [call.args[6] - _RENDERING.seed for call in calls])
        self.assertEqual([210, 150, 80], result[128, [40, 130, 210], 0].tolist())
        self.assertTrue(calls[2].kwargs["locked"][:, 6:].all())
        protected = cv2.imread(str(self.folder / "r02_p7_protected.png"), cv2.IMREAD_GRAYSCALE) > 0
        self.assertTrue(protected[:, 90:].all())
        self.assertFalse(numpy.load(self.folder / "r02_p7_alpha.npy")[protected].any())
        order = tomllib.loads((self.folder / "order.toml").read_text())
        self.assertEqual([[4, 2], [2, 7]], order["overlap_pairs"])
        metrics = tomllib.loads((self.folder / "r02_p7_protection.toml").read_text())
        self.assertTrue(metrics["head_estimated"])
        self.assertGreater(metrics["head_before"], metrics["head_after"])
        self.assertEqual(0, metrics["changed_protected_pixels"])

    def test_nearest_person_in_the_plan_goes_first_and_both_close_up_passes_lock_their_pixels(self) -> None:
        self.disparity[self.near] = 1
        self.painter.paint.side_effect = None
        self.painter.paint.return_value = self.full[:, :, :3]
        self._depict(self.near, ~self.near, depth=replace(_DEPTH, two_pass_close_up=True, target_head_ratio=0.1))
        first, second, zoom, refinement = self.painter.paint.call_args_list
        self.assertEqual([7, 7, 2, 2], [call.args[6] - _RENDERING.seed for call in (first, second, zoom, refinement)])
        self.assertTrue(zoom.kwargs["locked"][8, 10])
        self.assertFalse(zoom.kwargs["locked"][8, 15])
        self.assertTrue(refinement.kwargs["locked"][8, 15])

    def test_fallback_pastes_the_mask_but_only_locks_the_thresholded_foreground(self) -> None:
        weak = self.full.copy()
        weak[:, :250, 3] = 127
        self.remover.cut_out.side_effect = [weak, self.full]
        with self.assertLogs(staged.LOGGER, level="WARNING") as logs:
            result = self._depict(~self.near, self.near, depth=replace(_DEPTH, feather_pixels=1))
        self.assertIn("coverage=", logs.output[0])
        self.assertEqual([150, 80], result[128, [170, 200], 0].tolist())
        protected = cv2.imread(str(self.folder / "r01_p7_protected.png"), cv2.IMREAD_GRAYSCALE)
        numpy.testing.assert_array_equal(protected > 0, self.columns >= 250)
        metrics = tomllib.loads((self.folder / "r00_p2_protection.toml").read_text())
        self.assertTrue(metrics["fallback"])
        self.assertLess(metrics["matte_coverage"], 0.4)

    def test_protection_can_remove_the_entire_remaining_head_mask(self) -> None:
        self._depict(self.near, self.near, depth=replace(_DEPTH, head_area_mask=True))
        self.painter.paint.assert_called_once()
        metrics = tomllib.loads((self.folder / "r01_p7_protection.toml").read_text())
        self.assertTrue(metrics["skipped_empty"])
        self.assertGreater(metrics["mask_before"], 0)
        self.assertEqual(0, metrics["mask_after"])

    def test_changed_protected_rgb_is_fatal(self) -> None:
        with patch.object(staged, "blended_back", side_effect=[self.full[:, :, :3], self.full[:, :, :3] * 0]):
            with self.assertRaisesRegex(RuntimeError, "protected pixels"):
                self._depict(self.far, self.near)
