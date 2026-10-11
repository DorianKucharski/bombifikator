from __future__ import annotations

import unittest

import numpy

from sharedkernel.utils.geometry import BoundingBox
from transform.depth_occlusion import nearer_than_person, person_disparity
from transform.person_compositor import PlacedCharacter, behind

_BOX = BoundingBox(left=20, top=10, right=60, bottom=90)


def _scene() -> tuple[numpy.ndarray, numpy.ndarray]:
    disparity = numpy.full((100, 100), 2.0, dtype=numpy.float32)
    silhouette = numpy.zeros((100, 100), dtype=bool)
    silhouette[10:90, 30:50] = True
    disparity[silhouette] = 5.0
    disparity[70:100, 0:100] = 8.0
    return disparity, silhouette


class TestDepthOcclusion(unittest.TestCase):

    def test_person_level_is_the_median_under_the_silhouette(self) -> None:
        disparity, silhouette = _scene()
        self.assertEqual(5.0, person_disparity(disparity, silhouette, 50.0))

    def test_nearer_table_occludes(self) -> None:
        disparity, silhouette = _scene()
        nearer = nearer_than_person(disparity, silhouette, numpy.zeros_like(silhouette), _BOX, 50.0, 0.1, 0.01)
        self.assertTrue(nearer[80, 10])

    def test_farther_wall_does_not_occlude(self) -> None:
        disparity, silhouette = _scene()
        nearer = nearer_than_person(disparity, silhouette, numpy.zeros_like(silhouette), _BOX, 50.0, 0.1, 0.01)
        self.assertFalse(nearer[30, 10])

    def test_replaced_people_never_occlude(self) -> None:
        disparity, silhouette = _scene()
        replaced = numpy.zeros_like(silhouette)
        replaced[60:100, 0:20] = True
        nearer = nearer_than_person(disparity, silhouette, replaced, _BOX, 50.0, 0.1, 0.01)
        self.assertFalse(nearer[80, 10])

    def test_specks_nearer_than_the_person_are_ignored(self) -> None:
        disparity, silhouette = _scene()
        disparity[30, 10] = 9.0
        nearer = nearer_than_person(disparity, silhouette, numpy.zeros_like(silhouette), _BOX, 50.0, 0.1, 0.02)
        self.assertFalse(nearer[30, 10])

    def test_floor_at_the_feet_does_not_occlude_when_measured_from_the_nearest_part(self) -> None:
        disparity, silhouette = _scene()
        disparity[80:90, 30:50] = 8.0
        nearer = nearer_than_person(disparity, silhouette, numpy.zeros_like(silhouette), _BOX, 90.0, 0.1, 0.01)
        self.assertFalse(nearer[85, 10])

    def test_character_is_hidden_only_behind_occluders(self) -> None:
        canvas = numpy.zeros((100, 100, 4), dtype=numpy.uint8)
        canvas[10:90, 10:70] = 200
        occluders = numpy.zeros((100, 100), dtype=bool)
        occluders[70:100] = True
        hidden = behind(PlacedCharacter(canvas=canvas, drawn_pixels=80 * 60, drawn_height=80), occluders)
        self.assertEqual((0, 200), (int(hidden.canvas[80, 30, 3]), int(hidden.canvas[40, 65, 3])))
