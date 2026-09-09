from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy

from sharedkernel.config_provider import ConfigProvider
from transform.background_plate import render_plate
from transform.person_compositor import toned_like, with_people_removed
from transform.transform_config import RenderingConfig

_PLATE_CONFIG = """
[transform.rendering]
plate_pixels = 100
"""


class _FlatInpainter:
    def __init__(self, fill: int) -> None:
        self._fill = fill
        self.asked_shapes: list[tuple[int, int]] = []

    def inpainted(self, photo: numpy.ndarray, people: numpy.ndarray) -> numpy.ndarray:
        self.asked_shapes.append(photo.shape[:2])
        filled = photo.copy()
        filled[people.astype(bool)] = self._fill
        return filled


class TestBackgroundPlate(unittest.TestCase):

    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        config_path = Path(self._directory.name) / "config.toml"
        config_path.write_text(_PLATE_CONFIG, encoding="utf-8")
        self._rendering = RenderingConfig.from_config_provider(ConfigProvider.from_file(config_path))
        self._photo = numpy.full((80, 80, 3), 10, dtype=numpy.uint8)
        self._people = numpy.zeros((80, 80), dtype=numpy.uint8)
        self._people[20:60, 20:60] = 1

    def tearDown(self) -> None:
        self._directory.cleanup()

    def test_the_hole_is_filled_and_the_plate_keeps_the_size_of_the_photograph(self) -> None:
        plate = render_plate(_FlatInpainter(200), self._photo, self._people, self._rendering)
        self.assertEqual(self._photo.shape, plate.shape)
        self.assertGreater(int(plate[40, 40, 0]), 100)

    def test_the_whole_frame_goes_to_the_inpainter_in_one_pass(self) -> None:
        inpainter = _FlatInpainter(200)
        render_plate(inpainter, self._photo, self._people, self._rendering)
        self.assertEqual([(80, 80)], inpainter.asked_shapes)

    def test_a_photograph_over_the_budget_is_inpainted_smaller(self) -> None:
        inpainter = _FlatInpainter(200)
        photo = numpy.full((200, 400, 3), 10, dtype=numpy.uint8)
        people = numpy.zeros((200, 400), dtype=numpy.uint8)
        people[50:150, 50:150] = 1
        plate = render_plate(inpainter, photo, people, self._rendering)
        self.assertEqual([(50, 100)], inpainter.asked_shapes)
        self.assertEqual(photo.shape, plate.shape)

    def test_a_photograph_without_people_never_reaches_the_inpainter(self) -> None:
        inpainter = _FlatInpainter(200)
        plate = render_plate(inpainter, self._photo, numpy.zeros((80, 80), dtype=numpy.uint8), self._rendering)
        self.assertTrue(numpy.array_equal(self._photo, plate))
        self.assertEqual([], inpainter.asked_shapes)


class TestPlateBlending(unittest.TestCase):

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


if __name__ == "__main__":
    unittest.main()
