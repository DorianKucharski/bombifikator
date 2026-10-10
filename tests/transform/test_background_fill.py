from __future__ import annotations

import unittest

import numpy

from transform.background_fill import hole_to_fill


class TestHoleToFill(unittest.TestCase):

    def test_hole_grows_around_the_residual(self) -> None:
        residual = numpy.zeros((50, 50), dtype=bool)
        residual[20:30, 20:30] = True
        hole = hole_to_fill(residual, numpy.zeros_like(residual), grow_pixels=3)
        self.assertTrue(hole[18, 25])
        self.assertGreater(hole.sum(), residual.sum())

    def test_hole_never_covers_a_character(self) -> None:
        residual = numpy.zeros((50, 50), dtype=bool)
        residual[20:30, 20:30] = True
        covered = numpy.zeros_like(residual)
        covered[30:40, 20:30] = True
        self.assertFalse((hole_to_fill(residual, covered, grow_pixels=3) & covered).any())


if __name__ == "__main__":
    unittest.main()
