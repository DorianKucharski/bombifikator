from __future__ import annotations

import unittest

import numpy

from sharedkernel.utils.geometry import BoundingBox
from transform.scene_inpainting import inpaint_window, pasted_back, window_image, window_mask

_PHOTO_SHAPE = (600, 800, 3)
_PERSON = BoundingBox(left=300, top=200, right=400, bottom=500)


class TestInpaintWindow(unittest.TestCase):

    def test_the_window_adds_context_around_the_person(self) -> None:
        window = inpaint_window(_PERSON, _PHOTO_SHAPE, 0.5, 1024)
        self.assertEqual(BoundingBox(left=250, top=50, right=450, bottom=600), window.region)

    def test_the_window_stays_inside_the_photo(self) -> None:
        window = inpaint_window(BoundingBox(left=0, top=0, right=100, bottom=100), _PHOTO_SHAPE, 1.0, 1024)
        self.assertEqual(BoundingBox(left=0, top=0, right=200, bottom=200), window.region)

    def test_the_render_size_keeps_the_longer_side_and_divides_by_sixteen(self) -> None:
        window = inpaint_window(_PERSON, _PHOTO_SHAPE, 0.5, 1024)
        self.assertEqual(1024, window.render_height)
        self.assertEqual(0, window.render_width % 16)
        self.assertAlmostEqual(200 / 550, window.render_width / window.render_height, delta=0.03)


class TestPastingBack(unittest.TestCase):

    def test_window_crops_are_scaled_to_the_render_size(self) -> None:
        window = inpaint_window(_PERSON, _PHOTO_SHAPE, 0.5, 512)
        image = window_image(numpy.zeros(_PHOTO_SHAPE, dtype=numpy.uint8), window)
        mask = window_mask(numpy.zeros(_PHOTO_SHAPE[:2], dtype=numpy.uint8), window)
        self.assertEqual((window.render_height, window.render_width, 3), image.shape)
        self.assertEqual((window.render_height, window.render_width), mask.shape)

    def test_only_the_masked_pixels_change(self) -> None:
        canvas = numpy.zeros(_PHOTO_SHAPE, dtype=numpy.uint8)
        mask = numpy.zeros(_PHOTO_SHAPE[:2], dtype=numpy.uint8)
        mask[250:450, 320:380] = 1
        window = inpaint_window(_PERSON, _PHOTO_SHAPE, 0.5, 512)
        painted = numpy.full((window.render_height, window.render_width, 3), 200, dtype=numpy.uint8)
        composited = pasted_back(canvas, painted, mask, window, 5)
        self.assertEqual(200, composited[350, 350, 0])
        self.assertEqual(0, composited[100, 300, 0])
        self.assertEqual(0, composited[350, 600, 0])


if __name__ == "__main__":
    unittest.main()
