from __future__ import annotations

import unittest

import numpy

from sharedkernel.utils.geometry import BoundingBox
from transform.character_isolator import isolated_figure
from transform.person_models import PersonInstance

_ALPHA_CHANNEL = 3


def _figure(mask: numpy.ndarray) -> PersonInstance:
    rows, columns = numpy.nonzero(mask)
    return PersonInstance(
            person_index=0,
            box=BoundingBox(int(columns.min()), int(rows.min()), int(columns.max()), int(rows.max())),
            mask=mask,
            confidence=0.9,
    )


class TestCharacterIsolator(unittest.TestCase):

    def test_prop_touching_the_figure_is_dropped(self) -> None:
        character = numpy.zeros((200, 200, 4), dtype=numpy.uint8)
        character[40:160, 80:120, _ALPHA_CHANNEL] = 255
        character[120:160, 120:190, _ALPHA_CHANNEL] = 255
        figure_mask = numpy.zeros((200, 200), dtype=bool)
        figure_mask[40:160, 80:120] = True
        isolated = isolated_figure(character, (_figure(figure_mask),), 0.005)
        self.assertEqual(255, int(isolated[100, 100, _ALPHA_CHANNEL]))
        self.assertEqual(0, int(isolated[140, 185, _ALPHA_CHANNEL]))

    def test_the_figure_itself_survives_the_restriction(self) -> None:
        character = numpy.zeros((200, 200, 4), dtype=numpy.uint8)
        character[40:160, 80:120, _ALPHA_CHANNEL] = 255
        figure_mask = numpy.zeros((200, 200), dtype=bool)
        figure_mask[45:155, 85:115] = True
        isolated = isolated_figure(character, (_figure(figure_mask),), 0.02)
        self.assertEqual(255, int(isolated[50, 100, _ALPHA_CHANNEL]))

    def test_without_a_segmented_figure_the_largest_component_is_kept(self) -> None:
        character = numpy.zeros((200, 200, 4), dtype=numpy.uint8)
        character[40:160, 80:120, _ALPHA_CHANNEL] = 255
        character[10:20, 10:20, _ALPHA_CHANNEL] = 255
        isolated = isolated_figure(character, (), 0.02)
        self.assertEqual(255, int(isolated[100, 100, _ALPHA_CHANNEL]))
        self.assertEqual(0, int(isolated[15, 15, _ALPHA_CHANNEL]))

    def test_a_figure_missing_the_cut_out_falls_back_to_the_largest_component(self) -> None:
        character = numpy.zeros((200, 200, 4), dtype=numpy.uint8)
        character[40:160, 80:120, _ALPHA_CHANNEL] = 255
        figure_mask = numpy.zeros((200, 200), dtype=bool)
        figure_mask[10:20, 180:190] = True
        isolated = isolated_figure(character, (_figure(figure_mask),), 0.005)
        self.assertEqual(255, int(isolated[100, 100, _ALPHA_CHANNEL]))


if __name__ == "__main__":
    unittest.main()
