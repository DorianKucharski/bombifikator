from __future__ import annotations

import unittest

import numpy

from training.curation_sheet import build_curation_sheet, grid_width_for


def _images(count: int) -> dict[str, numpy.ndarray]:
    return {f"token_{index:02d}": numpy.full((40, 30, 3), index, dtype=numpy.uint8) for index in range(count)}


class TestCurationSheet(unittest.TestCase):

    def test_the_grid_stays_square(self) -> None:
        self.assertEqual(8, grid_width_for(63))
        self.assertEqual(5, grid_width_for(25))

    def test_a_single_image_fills_one_tile(self) -> None:
        sheet = build_curation_sheet(_images(1), 100)
        self.assertEqual(100, sheet.shape[1])

    def test_the_last_row_is_padded_to_the_grid(self) -> None:
        sheet = build_curation_sheet(_images(5), 50)
        self.assertEqual(3 * 50, sheet.shape[1])
        self.assertEqual(2, sheet.shape[0] // (50 + 22))


if __name__ == "__main__":
    unittest.main()
