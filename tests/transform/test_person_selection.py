from __future__ import annotations

import unittest

import numpy

from sharedkernel.utils.geometry import BoundingBox
from transform.person_selection import DetectedPerson, completed, in_foreground


def _person(top: int, bottom: int, left: int, right: int, confidence: float = 0.9) -> DetectedPerson:
    mask = numpy.zeros((100, 100), dtype=bool)
    mask[top:bottom, left:right] = True
    return DetectedPerson(box=BoundingBox(left=left, top=top, right=right, bottom=bottom), mask=mask,
                          confidence=confidence)


class TestCompleted(unittest.TestCase):

    def test_a_cut_off_person_takes_the_head_from_a_containing_detection(self) -> None:
        body = _person(50, 100, 20, 60)
        whole = _person(30, 100, 20, 60, confidence=0.13)
        grown = completed((body,), (body, whole), containment=0.9, max_growth=1.6)[0]
        self.assertEqual(30, grown.box.top)
        self.assertEqual(whole.pixel_area, grown.pixel_area)

    def test_a_detection_much_larger_than_the_person_is_ignored(self) -> None:
        body = _person(80, 100, 20, 40)
        crowd = _person(0, 100, 0, 100, confidence=0.13)
        self.assertEqual(body.pixel_area, completed((body,), (body, crowd), 0.9, 1.6)[0].pixel_area)

    def test_a_detection_that_misses_the_person_is_ignored(self) -> None:
        body = _person(50, 100, 20, 60)
        beside = _person(40, 100, 50, 95, confidence=0.13)
        self.assertEqual(body.pixel_area, completed((body,), (body, beside), 0.9, 1.6)[0].pixel_area)

    def test_growth_never_takes_pixels_of_another_person(self) -> None:
        body = _person(50, 100, 20, 60)
        head_of_neighbour = _person(30, 50, 20, 40)
        whole = _person(30, 100, 20, 60, confidence=0.13)
        grown = completed((body, head_of_neighbour), (body, head_of_neighbour, whole), 0.9, 1.6)[0]
        self.assertFalse((grown.mask & head_of_neighbour.mask).any())


class TestInForeground(unittest.TestCase):

    def test_people_much_shorter_than_the_tallest_are_dropped(self) -> None:
        near, far = _person(0, 100, 0, 30), _person(60, 90, 50, 60)
        self.assertEqual((near,), in_foreground((near, far), height_ratio=0.5, area_ratio=0.35))

    def test_people_of_similar_height_are_kept(self) -> None:
        left, right = _person(0, 100, 0, 30), _person(30, 100, 50, 80)
        self.assertEqual((left, right), in_foreground((left, right), height_ratio=0.5, area_ratio=0.35))

    def test_a_short_but_large_person_seen_from_above_is_kept(self) -> None:
        standing, from_above = _person(0, 100, 0, 20), _person(60, 100, 30, 100)
        self.assertEqual((standing, from_above),
                         in_foreground((standing, from_above), height_ratio=0.5, area_ratio=0.35))

    def test_no_people_stay_no_people(self) -> None:
        self.assertEqual((), in_foreground((), height_ratio=0.5, area_ratio=0.35))


if __name__ == "__main__":
    unittest.main()
