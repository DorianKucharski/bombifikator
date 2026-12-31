from __future__ import annotations

import unittest

import numpy

from scripts.edit_residue import Counts, Thresholds, residue, zones
from sharedkernel.utils.geometry import BoundingBox
from transform.scene_inpainting import InpaintWindow


class TestEditResidue(unittest.TestCase):
    def setUp(self) -> None:
        self.limits = Thresholds(3, 12, 100, 15, 4, 0.3, 0.1)
        self.photo = numpy.full((9, 9, 3), 150, dtype=numpy.uint8)

    def test_difference_at_threshold_is_excluded(self) -> None:
        self.assertTrue(residue(self.photo, self.photo - 11, self.limits).surviving.all())
        self.assertFalse(residue(self.photo, self.photo - 12, self.limits).surviving.any())

    def test_difference_is_averaged_over_channels_and_neighbors(self) -> None:
        result = self.photo.copy()
        result[4, 4, 0] = 0
        self.assertTrue(residue(self.photo, result, self.limits).surviving[4, 4])

    def test_flat_white_and_gray_exclude_dark_colored_and_textured_pixels(self) -> None:
        result = self.photo.copy()
        result[:3] = 255
        result[6:, :3] = 30
        result[6:, 6:] = (120, 150, 150)
        flat = residue(self.photo, result, self.limits).flat
        self.assertTrue(flat[1, 1] and flat[4, 4])
        self.assertFalse(flat[7, 1] or flat[7, 7] or flat[2, 1])

    def test_empty_zone_has_no_rate(self) -> None:
        self.assertEqual({"pixels": 0}, Counts(0, 0, 0).rates())

    def test_mask_splits_into_head_body_edge_and_core(self) -> None:
        mask = numpy.zeros((16, 16), dtype=bool)
        mask[3:9, 3:9] = True
        window = InpaintWindow(BoundingBox(0, 0, 16, 16), 16, 16)
        parts = zones(mask, numpy.ones_like(mask), BoundingBox(3, 3, 9, 5), window, 1)
        self.assertEqual([12, 24, 20, 16, 220], [parts[k].sum() for k in ("head", "body", "edge", "core", "ring")])

    def test_grid_is_scaled_and_offset_from_the_rendered_window(self) -> None:
        area = numpy.zeros((14, 22), dtype=bool)
        area[3:11, 2:16] = True
        window = InpaintWindow(BoundingBox(2, 3, 18, 11), 32, 16)
        parts = zones(area, area, window.region, window, 1)
        self.assertTrue(parts["full"][3:11, 2:10].all())
        self.assertTrue(parts["mixed"][3:11, 10:16].all())
        numpy.testing.assert_array_equal(area, parts["mixed"] | parts["full"])


if __name__ == "__main__":
    unittest.main()
