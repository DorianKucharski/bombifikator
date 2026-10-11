from __future__ import annotations

import unittest

import numpy

from sharedkernel.utils.geometry import BoundingBox
from transform.head_locator import head_box, isolated, on_white


class TestHeadBox(unittest.TestCase):

    def test_the_most_confident_head_wins(self) -> None:
        candidates = [(0.3, BoundingBox(0, 0, 10, 10)), (0.6, BoundingBox(50, 0, 70, 20))]
        self.assertEqual(BoundingBox(50, 0, 70, 20), head_box(candidates, 100, 100, 0.7, 0.5))

    def test_a_box_over_the_whole_figure_is_not_a_head(self) -> None:
        candidates = [(0.6, BoundingBox(0, 0, 100, 95)), (0.3, BoundingBox(30, 0, 60, 30))]
        self.assertEqual(BoundingBox(30, 0, 60, 30), head_box(candidates, 100, 100, 0.7, 0.5))

    def test_a_face_inside_a_larger_head_merges_so_the_headwear_counts(self) -> None:
        candidates = [(0.4, BoundingBox(20, 20, 50, 50)), (0.3, BoundingBox(10, 0, 60, 52))]
        self.assertEqual(BoundingBox(10, 0, 60, 52), head_box(candidates, 100, 100, 0.7, 0.5))

    def test_a_merely_overlapping_head_stays_out(self) -> None:
        candidates = [(0.4, BoundingBox(0, 0, 40, 40)), (0.3, BoundingBox(30, 10, 70, 50))]
        self.assertEqual(BoundingBox(0, 0, 40, 40), head_box(candidates, 100, 100, 0.7, 0.5))

    def test_a_separate_detection_stays_out_of_the_head(self) -> None:
        candidates = [(0.4, BoundingBox(0, 0, 20, 20)), (0.3, BoundingBox(60, 60, 80, 80))]
        self.assertEqual(BoundingBox(0, 0, 20, 20), head_box(candidates, 100, 100, 0.7, 0.5))

    def test_no_plausible_detection_means_no_head(self) -> None:
        self.assertIsNone(head_box([(0.9, BoundingBox(0, 0, 100, 100))], 100, 100, 0.7, 0.5))


class TestIsolation(unittest.TestCase):

    def test_everything_outside_the_person_turns_white(self) -> None:
        image = numpy.zeros((10, 10, 3), dtype=numpy.uint8)
        mask = numpy.zeros((10, 10), dtype=bool)
        mask[2:5, 2:5] = True
        crop = isolated(image, mask, BoundingBox(1, 1, 6, 6))
        self.assertEqual((5, 5, 3), crop.shape)
        self.assertEqual(255, int(crop[0, 0, 0]))
        self.assertEqual(0, int(crop[2, 2, 0]))

    def test_transparent_character_pixels_turn_white(self) -> None:
        character = numpy.zeros((2, 2, 4), dtype=numpy.uint8)
        character[0, 0, 3] = 255
        flattened = on_white(character)
        self.assertEqual(0, int(flattened[0, 0, 0]))
        self.assertEqual(255, int(flattened[1, 1, 0]))


if __name__ == "__main__":
    unittest.main()
