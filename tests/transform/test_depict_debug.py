from __future__ import annotations

import tomllib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy

from sharedkernel.utils.geometry import BoundingBox
from transform.depict_debug import write_depict_debug
from transform.painting_plan import PaintingTask
from transform.scene_inpainting import InpaintWindow


class TestDepictDebug(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.folder = root / "depict_debug" / "group"
        box = BoundingBox(2, 1, 5, 3)
        task = PaintingTask("group", 3, "slug", box, "", "", "")
        window = InpaintWindow(box, 6, 4)
        self.painted = numpy.arange(72, dtype=numpy.uint8).reshape(4, 6, 3)
        self.matte = numpy.arange(96, dtype=numpy.uint8).reshape(4, 6, 4)[:, :, 3]
        self.mask = numpy.zeros((5, 8), numpy.uint8)
        self.mask[1:3, 2:5] = 1
        self.kept = self.mask.astype(bool)
        self.kept[1, 3] = False
        write_depict_debug(root, task, 0, window, self.painted, self.matte, self.mask, self.kept)

    def test_window_and_matte_preserve_every_rendered_value(self) -> None:
        for name, expected in (("window", self.painted), ("matte", self.matte)):
            actual = cv2.imread(str(self.folder / f"r00_p3_{name}.png"), cv2.IMREAD_UNCHANGED)
            numpy.testing.assert_array_equal(expected, actual)

    def test_masks_show_the_painted_and_kept_pixels_on_the_full_photo(self) -> None:
        for name, expected in (("mask", self.mask), ("kept", self.kept)):
            actual = cv2.imread(str(self.folder / f"r00_p3_{name}.png"), cv2.IMREAD_UNCHANGED)
            numpy.testing.assert_array_equal(expected * 255, actual)

    def test_geometry_maps_the_render_to_the_photo(self) -> None:
        geometry = tomllib.loads((self.folder / "r00_p3.toml").read_text())
        self.assertEqual({"left": 2, "top": 1, "width": 3, "height": 2,
                          "render_width": 6, "render_height": 4}, geometry)


if __name__ == "__main__":
    unittest.main()
