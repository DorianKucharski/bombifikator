from __future__ import annotations

import unittest

import numpy

from sharedkernel.utils.geometry import BoundingBox
from transform.character_blending import toned_into_scene, with_contact_shadow

_ALPHA_CHANNEL = 3


def _opaque_character(value: int) -> numpy.ndarray:
    character = numpy.zeros((200, 200, 4), dtype=numpy.uint8)
    character[:, :, :3] = value
    character[:, :, _ALPHA_CHANNEL] = 255
    return character


class TestSceneTone(unittest.TestCase):

    def test_a_bright_figure_darkens_towards_a_dark_scene(self) -> None:
        photo = numpy.full((200, 200, 3), 20, dtype=numpy.uint8)
        toned = toned_into_scene(_opaque_character(220), photo, BoundingBox(80, 40, 120, 160), 0.35)
        self.assertLess(int(toned[100, 100, 0]), 220)

    def test_the_shift_stays_partial(self) -> None:
        photo = numpy.full((200, 200, 3), 20, dtype=numpy.uint8)
        toned = toned_into_scene(_opaque_character(220), photo, BoundingBox(80, 40, 120, 160), 0.35)
        self.assertGreater(int(toned[100, 100, 0]), 20)

    def test_zero_strength_leaves_the_figure_alone(self) -> None:
        photo = numpy.full((200, 200, 3), 20, dtype=numpy.uint8)
        character = _opaque_character(220)
        self.assertTrue(numpy.array_equal(
                character, toned_into_scene(character, photo, BoundingBox(80, 40, 120, 160), 0.0)))

    def test_a_scene_matching_the_figure_changes_nothing(self) -> None:
        photo = numpy.full((200, 200, 3), 220, dtype=numpy.uint8)
        character = _opaque_character(220)
        self.assertTrue(numpy.array_equal(
                character, toned_into_scene(character, photo, BoundingBox(80, 40, 120, 160), 0.35)))

    def test_a_fully_transparent_figure_is_left_alone(self) -> None:
        photo = numpy.full((200, 200, 3), 20, dtype=numpy.uint8)
        character = numpy.zeros((200, 200, 4), dtype=numpy.uint8)
        self.assertTrue(numpy.array_equal(
                character, toned_into_scene(character, photo, BoundingBox(80, 40, 120, 160), 0.35)))


class TestContactShadow(unittest.TestCase):

    def test_the_ground_beside_the_feet_gets_darker(self) -> None:
        photo = numpy.full((200, 200, 3), 200, dtype=numpy.uint8)
        covered = numpy.zeros((200, 200), dtype=bool)
        covered[40:160, 90:110] = True
        self.assertLess(int(with_contact_shadow(photo, covered, 0.4)[159, 88, 0]), 200)

    def test_the_figure_itself_is_not_darkened(self) -> None:
        photo = numpy.full((200, 200, 3), 200, dtype=numpy.uint8)
        covered = numpy.zeros((200, 200), dtype=bool)
        covered[40:160, 90:110] = True
        self.assertEqual(200, int(with_contact_shadow(photo, covered, 0.4)[100, 100, 0]))

    def test_the_shadow_stays_near_the_feet(self) -> None:
        photo = numpy.full((200, 200, 3), 200, dtype=numpy.uint8)
        covered = numpy.zeros((200, 200), dtype=bool)
        covered[40:160, 90:110] = True
        self.assertEqual(200, int(with_contact_shadow(photo, covered, 0.4)[45, 60, 0]))

    def test_nothing_covered_casts_no_shadow(self) -> None:
        photo = numpy.full((200, 200, 3), 200, dtype=numpy.uint8)
        covered = numpy.zeros((200, 200), dtype=bool)
        self.assertTrue(numpy.array_equal(photo, with_contact_shadow(photo, covered, 0.4)))

    def test_zero_darkness_casts_no_shadow(self) -> None:
        photo = numpy.full((200, 200, 3), 200, dtype=numpy.uint8)
        covered = numpy.zeros((200, 200), dtype=bool)
        covered[40:160, 90:110] = True
        self.assertTrue(numpy.array_equal(photo, with_contact_shadow(photo, covered, 0.0)))


if __name__ == "__main__":
    unittest.main()
