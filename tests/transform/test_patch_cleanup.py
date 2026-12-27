from __future__ import annotations

import unittest

import cv2
import numpy

from transform.patch_cleanup import cleaned, flat_patches
from transform.transform_config import CleanupConfig

_CONFIG = CleanupConfig(window_pixels=5, max_deviation=6, min_area=64, outline_level=40,
                        max_channel_spread=44, max_outline_fraction=0.62, min_grey=55, max_grey=210,
                        min_mean=70, light_grey=150, neutral_spread=2, max_neutral_outline=0.33,
                        max_light_outline=0.85, rim_pixels=6, rim_max_grey=225)


class TestFlatPatches(unittest.TestCase):
    def setUp(self) -> None:
        self.photo = numpy.full((64, 64, 3), 128, dtype=numpy.uint8)
        self.mask = numpy.zeros((64, 64), dtype=bool)
        self.mask[12:52, 12:52] = True

    def test_an_open_flat_patch_is_found_inside_the_mask(self) -> None:
        patches = flat_patches(self.photo, self.mask, _CONFIG)
        numpy.testing.assert_array_equal(patches, self.mask)

    def test_a_black_outline_outside_the_mask_protects_the_whole_interior(self) -> None:
        cv2.rectangle(self.photo, (2, 2), (61, 61), (0, 0, 0), 2)
        self.assertFalse(flat_patches(self.photo, self.mask, _CONFIG).any())

    def test_texture_inside_the_mask_is_kept(self) -> None:
        self.photo[::2] = 160
        self.assertFalse(flat_patches(self.photo, self.mask, _CONFIG).any())

    def test_flat_background_outside_the_masks_is_kept(self) -> None:
        self.photo[self.mask] = 255
        self.assertFalse(flat_patches(self.photo, self.mask, _CONFIG).any())

    def test_small_separate_patches_do_not_count_towards_each_others_area(self) -> None:
        self.mask[:] = False
        self.mask[10:16, 10:16] = True
        self.mask[32:38, 32:38] = True
        self.assertFalse(flat_patches(self.photo, self.mask, _CONFIG).any())

    def test_a_light_rim_is_restored_up_to_the_black_outline(self) -> None:
        self.photo[:, 40:43] = 220
        self.photo[:, 43:45] = 0
        self.photo[:, 45:] = 245
        cleared = numpy.full_like(self.photo, 80)
        result = cleaned(self.photo, cleared, self.mask, _CONFIG)
        numpy.testing.assert_array_equal(result[30, 40:42], cleared[30, 40:42])
        numpy.testing.assert_array_equal(result[:, 43:], self.photo[:, 43:])

    def test_a_dark_textured_tail_attached_to_a_larger_patch_is_restored(self) -> None:
        self.photo[:] = (120, 128, 132)
        self.photo[39:52:2] = 65
        self.photo[40:52:2] = 35
        cleared = numpy.full_like(self.photo, 90)
        result = cleaned(self.photo, cleared, self.mask, _CONFIG)
        numpy.testing.assert_array_equal(result[48, 32], cleared[48, 32])

    def test_only_the_original_feather_can_extend_beyond_a_planned_mask(self) -> None:
        cleared = numpy.full_like(self.photo, 80)
        result = cleaned(self.photo, cleared, self.mask, _CONFIG, feather_pixels=9)
        numpy.testing.assert_array_equal(result[30, 54], cleared[30, 54])
        numpy.testing.assert_array_equal(result[30, 56:], self.photo[30, 56:])

    def test_feathering_stays_inside_the_mask_and_preserves_skin_and_white_cloth(self) -> None:
        self.photo[25:30, 25:30] = (120, 170, 230)
        self.photo[35:40, 35:40] = 245
        cleared = numpy.full_like(self.photo, 80)
        result = cleaned(self.photo, cleared, self.mask, _CONFIG)
        numpy.testing.assert_array_equal(result[20, 20], cleared[20, 20])
        self.assertTrue(80 < result[12, 12, 0] < 128)
        protected = ~self.mask | (self.photo[:, :, 2] > 128)
        numpy.testing.assert_array_equal(result[protected], self.photo[protected])


if __name__ == "__main__":
    unittest.main()
