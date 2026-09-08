from __future__ import annotations

import unittest

import numpy

from transform.background_plate import agreed_pixels
from transform.person_compositor import toned_like, with_people_removed


class TestBackgroundPlate(unittest.TestCase):

    def setUp(self) -> None:
        self._photo = numpy.full((60, 60, 3), 10, dtype=numpy.uint8)
        self._people = numpy.zeros((60, 60), dtype=numpy.uint8)
        self._people[20:40, 20:40] = 1
        self._plate = numpy.full((60, 60, 3), 10, dtype=numpy.uint8)
        self._plate[15:45, 15:45] = 200

    def test_the_middle_of_the_person_comes_from_the_plate(self) -> None:
        removed = with_people_removed(self._photo, self._plate, self._people, 5)
        self.assertGreater(int(removed[30, 30, 0]), int(self._photo[30, 30, 0]))

    def test_far_from_the_person_the_photograph_is_untouched(self) -> None:
        removed = with_people_removed(self._photo, self._plate, self._people, 5)
        self.assertEqual(10, int(removed[0, 0, 0]))

    def test_the_seam_is_feathered_not_hard(self) -> None:
        removed = with_people_removed(self._photo, self._plate, self._people, 15)
        edge = int(removed[20, 30, 0])
        self.assertTrue(10 < edge < int(removed[30, 30, 0]))

    def test_toning_shifts_the_plate_towards_the_photograph(self) -> None:
        outside = ~self._people.astype(bool)
        bright_plate = numpy.full((60, 60, 3), 200, dtype=numpy.uint8)
        self.assertLess(int(toned_like(bright_plate, self._photo, outside)[0, 0, 0]), 200)

    def test_toning_without_any_reference_area_leaves_the_plate(self) -> None:
        outside = numpy.zeros((60, 60), dtype=bool)
        self.assertTrue(numpy.array_equal(self._plate, toned_like(self._plate, self._photo, outside)))


class TestPlateConsensus(unittest.TestCase):

    def test_an_object_hallucinated_on_one_plate_loses_to_the_others(self) -> None:
        empty = numpy.full((20, 20, 3), 100, dtype=numpy.uint8)
        with_cone = empty.copy()
        with_cone[5:15, 5:15] = 250
        agreed = agreed_pixels((empty, with_cone, empty.copy()))
        self.assertEqual(100, int(agreed[10, 10, 0]))

    def test_what_every_plate_agrees_on_survives(self) -> None:
        plate = numpy.full((20, 20, 3), 100, dtype=numpy.uint8)
        plate[5:15, 5:15] = 250
        agreed = agreed_pixels((plate, plate.copy(), plate.copy()))
        self.assertEqual(250, int(agreed[10, 10, 0]))

    def test_a_single_plate_passes_through(self) -> None:
        plate = numpy.full((20, 20, 3), 100, dtype=numpy.uint8)
        self.assertTrue(numpy.array_equal(plate, agreed_pixels((plate,))))


if __name__ == "__main__":
    unittest.main()
