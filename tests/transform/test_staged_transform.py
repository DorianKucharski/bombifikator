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
from transform.transform_config import CleanupConfig, DepthPaintingConfig, RenderingConfig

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


if __name__ == "__main__":
    unittest.main()
