from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy

from sharedkernel.config_provider import ConfigProvider
from transform.cleanup_stage import cleanup_stage
from transform.transform_config import CleanupConfig, DepthPaintingConfig


class TestCleanupStage(unittest.TestCase):
    def test_only_numbered_person_masks_are_used_and_existing_outputs_are_safe(self) -> None:
        provider = ConfigProvider.from_file(Path(__file__).resolve().parents[2] / "config/config.toml")
        depth = DepthPaintingConfig.from_config_provider(provider)
        config = CleanupConfig.from_config_provider(provider)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            output = source / "new"
            for name in ("depicted", "cleared", "masks"):
                (source / name).mkdir()
            photo = numpy.full((100, 200, 3), 128, dtype=numpy.uint8)
            mask = numpy.zeros(photo.shape[:2], dtype=numpy.uint8)
            mask[:, :100] = 255
            cv2.imwrite(str(source / "depicted/a.png"), photo)
            cv2.imwrite(str(source / "cleared/a.png"), numpy.zeros_like(photo))
            cv2.imwrite(str(source / "masks/a_person10.png"), mask)
            cv2.imwrite(str(source / "masks/a_person10_drawn.png"), 255 - mask)

            self.assertEqual(1, cleanup_stage(source, output, depth, config))
            result = cv2.imread(str(output / "depicted/a.png"))
            self.assertFalse(result[50, 50].any())
            numpy.testing.assert_array_equal(result[:, 100:], photo[:, 100:])
            numpy.testing.assert_array_equal(cv2.imread(str(source / "depicted/a.png")), photo)
            with self.assertRaises(FileExistsError):
                cleanup_stage(source, output, depth, config)


if __name__ == "__main__":
    unittest.main()
