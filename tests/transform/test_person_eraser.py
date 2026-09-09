from __future__ import annotations

import unittest

import numpy

from sharedkernel.utils.geometry import BoundingBox
from transform.person_eraser import dilated, people_mask
from transform.person_models import PersonInstance


def _person(index: int, box: BoundingBox) -> PersonInstance:
    mask = numpy.zeros((200, 200), dtype=numpy.uint8)
    mask[box.top:box.bottom, box.left:box.right] = 1
    return PersonInstance(person_index=index, box=box, mask=mask, confidence=0.9)


class TestPeopleMask(unittest.TestCase):

    def test_every_person_lands_in_one_mask(self) -> None:
        mask = people_mask((200, 200), (_person(0, BoundingBox(10, 10, 40, 40)),
                                        _person(1, BoundingBox(150, 150, 180, 180))), 0.0)
        self.assertEqual(1, int(mask[20, 20]))
        self.assertEqual(1, int(mask[160, 160]))
        self.assertEqual(0, int(mask[100, 100]))

    def test_a_photograph_without_people_gives_an_empty_mask(self) -> None:
        self.assertFalse(people_mask((200, 200), (), 0.02).any())

    def test_the_mask_grows_past_the_silhouette(self) -> None:
        person = _person(0, BoundingBox(80, 80, 120, 120))
        grown = people_mask((200, 200), (person,), 0.05)
        self.assertEqual(0, int(person.mask[75, 100]))
        self.assertEqual(1, int(grown[75, 100]))


class TestDilation(unittest.TestCase):

    def test_a_tiny_ratio_still_grows_the_mask(self) -> None:
        mask = numpy.zeros((200, 200), dtype=numpy.uint8)
        mask[100, 100] = 1
        self.assertGreater(int(dilated(mask, 0.0).sum()), 1)


if __name__ == "__main__":
    unittest.main()
